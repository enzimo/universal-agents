"""Regressions from an audit of the wire verifier, the dead-letter path and the blob and trust readers.

Each test here failed on the code before its fix, except those marked as pinning
behaviour that must not change.

**Body rules over a newer minor's frame** (``custom_messages.wire.frame``). A frame that
states a newer minor version loses the fields this version does not know before its body
is checked against the schema (contract README, "Versions"), but the registry's body rules
still read the frame as received. So a rule's pointer can name a value no schema checked:
``wait.ended``'s ``ended.claim.ends_at`` beside ``why: record_removed``, whose schema has
no ``claim``. The "ends within" rule gave such a value to the timestamp parser and the
"unique" rule indexed a list item by a member it does not hold; both raised an ordinary
exception instead of refusing the frame. The durable receiver treats that as a handler
failure: it returns the frame for every one of its deliveries and then sets it aside as
``handler_failed``, although the sender is at fault and the refusal is ``invalid_body``.

**The raw copy of a dead letter** (``custom_transport.protocol1.dead_letters``). A try that
stored the raw copy and then failed to store the notice was retried without storing the
raw copy again. Each try works out where the copy goes from the host's identity as it is
then, so after a certificate or key change between the two tries the notice named a copy
that was never stored there.

**JSON another host wrote** (dead letters, blob metadata, blob-carried bodies, trust
records). Python's JSON decoder raises ``ValueError``, not ``JSONDecodeError``, for an
integer of more than 4,300 digits, and ``RecursionError`` for deep nesting. Readers that
name only ``JSONDecodeError`` let those through as unexpected errors, past the handling
written for content that does not parse.
"""

from __future__ import annotations

import asyncio
import copy
import json
import logging
import random
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Mapping, Optional

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from nats.errors import TimeoutError as NatsTimeoutError

from custom_messages.contracts.attachment_paths import coerce_attachment_items
from custom_messages.wire.frame import Receiver, VerifiedFrame, verify_frame
from custom_messages.wire.kinds import KINDS, PROTOCOL
from custom_messages.wire.partitions import arrival_subject
from custom_messages.wire.queues import agent_consumers
from custom_messages.wire.refusals import FrameRefused
from custom_transport.base import FetchPolicy
from custom_transport.protocol1 import blobs as blob_store
from custom_transport.protocol1 import dead_letters
from custom_transport.protocol1.blob_errors import BlobCorrupted, sha256_unpadded
from custom_transport.protocol1.contract_files import transport as contract_transport
from custom_transport.protocol1.dead_letters import DeadLetterSetter, dlq_raw_subject, parse_dlq_notice_subject
from custom_transport.protocol1.knowledge_blobs import resolve_reply_body
from custom_transport.protocol1.live import LiveHost
from custom_transport.protocol1.state_records import StateRecords
from custom_transport.protocol1.trust_state import PersistentTrustStore
from custom_transport.protocol1.work_blobs import (
    APPLICATION_JSON_MEDIA_TYPE,
    decode_root_request_blob,
    fetch_checkpoint_blob,
)
from protocol1_durable.durable_receiver import DurableConsumerSpec, Protocol1DurableReceiver
from storage.config import SqliteStorageSettings, StorageSettings
from storage.protocol1_durable_types import DurableDelivery
from storage.protocol1_replay_ledger import Protocol1ReplayLedger, ReplayStatus
from tests import message_contract_support as fixtures
from tests.protocol1_receiver_support import (
    INSTALLATION,
    TEAM,
    _BindOnlyFakeJetStream,
    _FakeClock,
    _FakeJetStreamMsg,
    _build_trust_and_hosts,
    _wait_until,
    example_identity,
)

# A frame the examples' team services sign for an agent's control queue.
WAIT_ENDED = "wait.ended/record-removed.json"
ACCESS_DECISION = "access.decision/denied.json"
CLAIM_ENDS_AT = "/body/ended/claim/ends_at"
ACCESS_LIST = "/body/status/access_list"
# More digits than Python converts to an integer (4,300), and deeper than its JSON decoder nests.
LONG_INTEGER = "1" * 5000
DEEP_NESTING = 200_000


def _next_minor() -> str:
    """The label of the minor after this version's own."""

    major, minor = PROTOCOL.split(".", 1)
    return f"{major}.{int(minor.split('-', 1)[0]) + 1}"


def _newer_minor_frame(name: str, member: str, value: Any) -> bytes:
    """The valid example ``name`` restated as a newer minor's frame with ``member`` of its body replaced, signed again."""

    frame = json.loads(json.dumps(fixtures.valid_frames()[name]))
    frame["protocol"] = _next_minor()
    frame["body"][member] = value
    return fixtures.resign(frame)


def _verify(data: bytes) -> VerifiedFrame:
    return fixtures.verify(data, json.loads(data))


def _record_removed_with_claim(ends_at: Any) -> bytes:
    return _newer_minor_frame(WAIT_ENDED, "ended", {"why": "record_removed", "claim": {"ends_at": ends_at}})


def _denied_with_access_list(access_list: Mapping[str, Any]) -> bytes:
    return _newer_minor_frame(ACCESS_DECISION, "status", {"state": "denied", "access_list": dict(access_list)})


# -- Body rules over a newer minor's frame ---------------------------------------------------------


@pytest.mark.parametrize(
    "ends_at",
    [
        "soon",
        "2026-02-30T00:00:00.000Z",  # no such day
        "2026-10-22T04:35:00Z",  # no milliseconds
        "2026-1-5T1:2:3.5Z",  # a time, but not in the protocol's form
        17,
        {"at": "2026-10-22T04:35:00.000Z"},
    ],
    ids=["text", "no-such-day", "no-milliseconds", "short-form", "number", "object"],
)
def test_ends_within_rule_refuses_an_end_time_no_schema_checked(ends_at: Any) -> None:
    with pytest.raises(FrameRefused) as refused:
        _verify(_record_removed_with_claim(ends_at))

    assert (refused.value.code, refused.value.at, refused.value.known_at) == ("invalid_body", CLAIM_ENDS_AT, CLAIM_ENDS_AT)


def test_ends_within_rule_refuses_a_start_time_no_schema_checked() -> None:
    """``access.decision`` bounds its access list's end by the list's own issue time; a denial has no list."""

    with pytest.raises(FrameRefused) as refused:
        _verify(_denied_with_access_list({"issued_at": "yesterday", "ends_at": "2026-10-22T04:35:00.000Z"}))

    assert (refused.value.code, refused.value.at) == ("invalid_body", f"{ACCESS_LIST}/issued_at")


def test_ends_within_rule_without_an_end_time_reads_no_start_time() -> None:
    """Pins: nothing to bound, so the rule passes whatever the start time holds, and the unknown field is dropped."""

    verified = _verify(_denied_with_access_list({"issued_at": "yesterday"}))

    assert "yesterday" not in repr(verified.body)


def test_ends_within_rule_still_bounds_times_a_newer_minor_put_where_the_schema_has_no_field() -> None:
    """Pins: the rules read the frame as received. The example is issued at 04:30:00 and a claim may end 900 seconds later."""

    _verify(_record_removed_with_claim("2026-10-22T04:45:00.000Z"))
    with pytest.raises(FrameRefused) as refused:
        _verify(_record_removed_with_claim("2026-10-22T04:45:00.001Z"))

    assert (refused.value.code, refused.value.at) == ("invalid_body", CLAIM_ENDS_AT)


def test_unique_rule_reads_a_list_item_without_the_member_it_compares() -> None:
    """``access.decision`` wants each tool of an access list once, by ``tool_id``; a denial's list is unchecked."""

    # One item without the member repeats nothing.
    _verify(_denied_with_access_list({"tools": [{}]}))
    # Two of them are the same value twice.
    with pytest.raises(FrameRefused) as refused:
        _verify(_denied_with_access_list({"tools": [{}, {}]}))

    assert (refused.value.code, refused.value.at) == ("invalid_body", f"{ACCESS_LIST}/tools")


# Values a newer minor could put where this version's schema has no field: not times, not lists of objects.
_UNCHECKED_VALUES: tuple[Any, ...] = (
    "soon", "", 17, True, [], {}, [{}], [{}, {}], [1, 1], ["x", "x"], {"a": {"b": 1}},
    "2026-10-22T04:35:00Z", "2026-02-30T00:00:00.000Z", "2026-10-22T04:35:00.000Z", "9999-12-31T23:59:59.999Z",
    {"ends_at": "soon", "issued_at": 5, "tools": [{}], "one_time": [{}, {}]},
)


def _rule_pointers(kind: str) -> list[str]:
    """Every place in a frame of ``kind`` that one of its body rules reads."""

    pointers: set[str] = set()
    for rule in KINDS[kind].body_rules:
        pointers.update(rule[key] for key in ("unique", "requires", "forbids", "allowed", "ends_within", "of")
                        if isinstance(rule.get(key), str))
        pointers.update(rule.get("any_of", ()))
        pointers.update(condition["at"] for condition in rule.get("when", ()))
    return sorted(pointer for pointer in pointers if pointer.startswith("/body/"))


def _put(frame: dict[str, Any], pointer: str, value: Any) -> None:
    holder = frame
    steps = pointer.strip("/").split("/")
    for step in steps[:-1]:
        if not isinstance(holder.get(step), dict):
            holder[step] = {}
        holder = holder[step]
    holder[steps[-1]] = value


def test_body_rules_only_ever_refuse_a_newer_minors_frame() -> None:
    """A signed frame never makes the verifier raise anything but a refusal, whatever sits where its rules read.

    Every valid example of a kind with body rules is restated as a newer minor's frame with
    unchecked values at the places those rules read, alone and in pairs. The choice is
    seeded, so a failure repeats.
    """

    chooser = random.Random(20261229)
    roles = fixtures.agent_roles()
    trust = fixtures.trust_store()
    raised: list[str] = []
    verified = 0
    for name, example in fixtures.valid_frames().items():
        pointers = _rule_pointers(example["kind"]) if example["kind"] in KINDS else []
        for _ in range(24 if pointers else 0):
            frame = copy.deepcopy(example)
            frame["protocol"] = _next_minor()
            for pointer in chooser.sample(pointers, k=min(len(pointers), chooser.choice((1, 1, 2)))):
                _put(frame, pointer, copy.deepcopy(chooser.choice(_UNCHECKED_VALUES)))
            data = fixtures.resign(frame)
            audience = frame["audience"]
            receiver = Receiver(audience["installation"], audience["team"], audience["target"], audience["id"],
                                audience.get("runtime", fixtures.RECEIVING_HOST),
                                roles.get((audience["team"], audience["id"])) if audience["target"] == "agent" else None,
                                audience["target"] == "edge" and audience["id"] in fixtures.OUTSIDE_EDGES)
            verified += 1
            try:
                verify_frame(data, trust=trust, receiver=receiver, arrived_on=frame["subject"], now=fixtures.NOW,
                             replay=lambda _key: None)
            except FrameRefused:
                pass
            except Exception as error:  # noqa: BLE001 - the defect this test exists to catch
                raised.append(f"{name}: {type(error).__name__}: {error} with {json.dumps(frame['body'])[:200]}")

    assert verified > 500, "the examples no longer cover the kinds with body rules"
    assert raised == [], f"{len(raised)} frames raised instead of being refused; first: {raised[0]}"


def test_durable_receiver_sets_such_a_frame_aside_as_invalid_body_on_its_first_delivery(tmp_path: Path) -> None:
    """The receiver's view of the same defect: a refusal is set aside at once; an exception is returned for another try."""

    clock = _FakeClock()
    _trust, _gw_id, _lead_id, nc, _gw_live, lead_live = _build_trust_and_hosts(tmp_path, clock, partition_count=8)
    ledger = Protocol1ReplayLedger(
        StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "recv.db"))),
        receiver_scope=f"researcher-2:{TEAM}",
    )
    handled: list[str] = []

    async def handler(delivery: DurableDelivery) -> ReplayStatus:
        handled.append(delivery.verified.frame.message_id)
        return ledger.record_standalone(delivery.admission)

    control = next(
        consumer
        for consumer in agent_consumers(contract_transport(), TEAM, "researcher-2", 8)
        if consumer.name == "control~researcher-2"
    )
    js = _BindOnlyFakeJetStream()
    receiver = Protocol1DurableReceiver(
        spec=DurableConsumerSpec.from_queue_consumer(control, policy=FetchPolicy.CONTINUOUS),
        js=js,
        live=lead_live,
        receiver=Receiver(INSTALLATION, TEAM, "agent", "researcher-2", "lead-host-1", agent_role="worker"),
        handler=handler,
        replay_ledger=ledger,
        dead_letter_setter=DeadLetterSetter(lead_live),
    )
    data = _record_removed_with_claim("soon")
    frame = json.loads(data)
    message = _FakeJetStreamMsg(
        subject=arrival_subject(frame["subject"], count=8),
        data=data,
        headers={"UA-Kind": frame["kind"], "UA-Id": frame["message_id"], "Nats-Msg-Id": frame["idempotency_key"]},
        stream=control.stream,
        seq=5,
        timestamp=clock.now,
    )

    async def scenario() -> None:
        await receiver.start()
        await js.queue.put(message)
        await _wait_until(lambda: message.ack_calls == 1 or bool(message.nak_calls))
        await receiver.stop()

    asyncio.run(scenario())

    assert message.nak_calls == [], "the frame was returned for another delivery instead of being refused"
    assert handled == []
    notices = [json.loads(payload) for subject, payload, _ in nc.dlq_publishes if ".dlq.notice." in subject]
    assert [(notice["body"]["reason"], notice["body"].get("pointer")) for notice in notices] == [
        ("invalid_body", CLAIM_ENDS_AT)
    ]


# -- The raw copy of a dead letter -----------------------------------------------------------------


class _RecordingJetStream:
    """A JetStream publisher that keeps what was stored and fails chosen publishes once."""

    def __init__(self) -> None:
        self.stored: dict[str, bytes] = {}
        self.attempts: list[str] = []
        # (text the subject holds, the error to raise, what to do before raising it)
        self.fail_once: list[tuple[str, Exception, Any]] = []

    async def publish(self, subject: str, payload: bytes, *, timeout: float = 5.0,
                      headers: Optional[dict[str, str]] = None) -> SimpleNamespace:
        self.attempts.append(subject)
        for index, (needle, error, before) in enumerate(self.fail_once):
            if needle in subject:
                self.fail_once.pop(index)
                if before is not None:
                    before()
                raise error
        self.stored[subject] = bytes(payload)
        return SimpleNamespace(stream=f"UA1_DLQ_{TEAM}", seq=len(self.stored))


class _RecordingConnection:
    def __init__(self) -> None:
        self.js = _RecordingJetStream()

    def jetstream(self) -> _RecordingJetStream:
        return self.js


class _HeldDelivery:
    """A delivered JetStream message, as the dead-letter setter reads it."""

    def __init__(self, data: bytes, subject: str) -> None:
        self.data = data
        self.subject = subject
        self.headers: dict[str, str] = {}
        self.reply = "$JS.ACK.UA1_PART_team_example~3.consumer.1.7.1.1792643400123456789.0"
        self.metadata = SimpleNamespace(
            stream="UA1_PART_team_example~3", sequence=SimpleNamespace(stream=7, consumer=1), num_delivered=1
        )
        self.ack_calls = 0
        self.in_progress_calls = 0

    async def ack(self) -> None:
        self.ack_calls += 1

    async def in_progress(self) -> None:
        self.in_progress_calls += 1


def _dead_letter_host() -> tuple[LiveHost, _RecordingJetStream]:
    connection = _RecordingConnection()
    host = LiveHost(
        connection,
        example_identity("worker-host-1", "test-worker-key-1", 3),
        PersistentTrustStore(fixtures.trust_store(), Path("/nonexistent")),
        clock=lambda: fixtures.NOW,
    )
    return host, connection.js


def _raw_subject_the_notice_names(js: _RecordingJetStream, host: LiveHost) -> str:
    notice_subjects = [subject for subject in js.stored if ".dlq.notice." in subject]
    assert len(notice_subjects) == 1
    named = parse_dlq_notice_subject(notice_subjects[0], TEAM)
    assert named is not None
    runtime, copy_id = named
    assert json.loads(js.stored[notice_subjects[0]])["body"]["raw"]["stored"] is True
    return dlq_raw_subject(TEAM, runtime, copy_id)


def test_dead_letter_retry_stores_the_raw_copy_again_after_its_destination_changed(
    caplog: pytest.LogCaptureFixture,
) -> None:
    host, js = _dead_letter_host()
    raw = b'{"not":"a frame"}'
    delivery = _HeldDelivery(raw, "ua.v1.team_example.gateway-1.work.agent.researcher-2.3")

    def rotate_application_key() -> None:
        # What a key-rotating renewal does to the identity between two tries: the copy id is
        # derived from the application key, so the next try names another raw subject.
        host.identity = replace(
            host.identity, keys=replace(host.identity.keys, application_key=Ed25519PrivateKey.generate())
        )

    js.fail_once.append((".dlq.notice.", NatsTimeoutError(), rotate_application_key))

    with caplog.at_level(logging.WARNING, logger="custom_transport.protocol1.dead_letters"):
        result = asyncio.run(DeadLetterSetter(host).set_aside_and_ack(delivery, reason="malformed", team=TEAM))

    assert result is not None and delivery.ack_calls == 1
    named = _raw_subject_the_notice_names(js, host)
    assert named == result.raw_subject
    assert js.stored.get(named) == raw, "the notice names a raw copy that was never stored under that subject"
    assert "event=protocol1_dlq_raw_copy_moved" in caplog.text


def test_dead_letter_retry_stores_the_raw_copy_once_while_its_destination_stays() -> None:
    """Pins: a retry that names the same raw subject does not send the bytes again."""

    host, js = _dead_letter_host()
    raw = b'{"not":"a frame"}'
    delivery = _HeldDelivery(raw, "ua.v1.team_example.gateway-1.work.agent.researcher-2.3")
    js.fail_once.append((".dlq.notice.", NatsTimeoutError(), None))

    result = asyncio.run(DeadLetterSetter(host).set_aside_and_ack(delivery, reason="malformed", team=TEAM))

    assert result is not None and delivery.ack_calls == 1
    assert js.stored.get(_raw_subject_the_notice_names(js, host)) == raw
    assert [subject for subject in js.attempts if ".dlq.raw." in subject] == [result.raw_subject]


# -- JSON another host wrote -----------------------------------------------------------------------


def _document_with_long_integer(**members: Any) -> bytes:
    text = json.dumps(members, separators=(",", ":"))
    return (text[:-1] + ',"n":' + LONG_INTEGER + "}").encode("utf-8")


def _deeply_nested() -> bytes:
    return b"[" * DEEP_NESTING + b"]" * DEEP_NESTING


def test_dead_letter_helpers_take_bytes_with_a_long_integer_as_content_that_does_not_parse() -> None:
    person_ref = "p-0123456789abcdefghijkl"
    raw = _document_with_long_integer(
        kind="task.request", issuer={"installation": INSTALLATION}, authority={"person": person_ref}
    )

    assert dead_letters.extract_unverified_claims(raw) == {}
    assert dead_letters.extract_claimed_issuer_installation(raw) is None
    assert dead_letters.extract_old_envelope_summary(raw) is None
    assert dead_letters.parse_max_deliveries_advisory(raw) is None
    # The matcher for copies that do not parse finds the person by their opaque reference.
    assert dead_letters.raw_copy_names_person(raw, person_ref=person_ref) is True
    assert dead_letters.raw_copy_names_person(raw, person_ref="p-zzzzzzzzzzzzzzzzzzzzzz") is False


def test_a_refused_frame_with_a_long_integer_can_be_set_aside() -> None:
    """Such bytes are refused as ``malformed``; before, building their notice raised and they were never set aside."""

    host, js = _dead_letter_host()
    raw = _document_with_long_integer(kind="task.request")
    delivery = _HeldDelivery(raw, "ua.v1.team_example.gateway-1.work.agent.researcher-2.3")

    result = asyncio.run(DeadLetterSetter(host).set_aside_and_ack(delivery, reason="malformed", team=TEAM))

    assert result is not None and delivery.ack_calls == 1
    assert js.stored[result.raw_subject] == raw
    notice = json.loads(js.stored[result.notice_subject])["body"]
    assert notice["reason"] == "malformed" and "claimed" not in notice


@pytest.mark.parametrize("metadata", [_document_with_long_integer(bucket="UA1_BLOBS"), _deeply_nested()],
                         ids=["long-integer", "deep-nesting"])
def test_blob_metadata_that_does_not_parse_is_corrupt_metadata(metadata: bytes) -> None:
    sha256 = sha256_unpadded(b"some content")

    with pytest.raises(BlobCorrupted):
        blob_store.parse_blob_metadata(metadata, expected_team=TEAM, expected_sha256=sha256)

    # The scans behind deleting a blob and sweeping orphan chunks read every metadata
    # message; one that does not parse is an entry without metadata, not the end of the scan.
    subject = blob_store.blob_metadata_subject(blob_store.blob_object_name(TEAM, sha256))
    entry = blob_store._parse_metadata_entry(subject, SimpleNamespace(seq=4, time=None, data=metadata))
    assert (entry.team, entry.sha256, entry.metadata) == (TEAM, sha256, None)


class _OneBlob:
    """A blob store that holds one object, as ``fetch_verified_blob`` reads it."""

    def __init__(self, content: bytes) -> None:
        self.content = content
        self.ref = {"sha256": sha256_unpadded(content), "size": len(content), "media_type": APPLICATION_JSON_MEDIA_TYPE}

    async def get(self, ref: Mapping[str, Any], *, max_bytes: Optional[int] = None) -> bytes:
        return self.content


@pytest.mark.parametrize("content", [_document_with_long_integer(instructions="Summarize the report."),
                                     _deeply_nested()], ids=["long-integer", "deep-nesting"])
def test_blob_carried_json_that_does_not_parse_is_a_corrupt_blob(content: bytes) -> None:
    """Receivers refuse a task whose blob is corrupt (``BlobCorrupted``); any other error counts as their own failure."""

    blobs = _OneBlob(content)

    with pytest.raises(BlobCorrupted):
        asyncio.run(decode_root_request_blob(blobs, blobs.ref))
    with pytest.raises(BlobCorrupted):
        asyncio.run(fetch_checkpoint_blob(blobs, blobs.ref))
    with pytest.raises(BlobCorrupted):
        asyncio.run(resolve_reply_body({"outcome": "ok", "page": {"type": "blob", "ref": blobs.ref}}, blobs))


def test_a_deeply_nested_trust_record_is_refused_as_malformed(tmp_path: Path) -> None:
    """Readers of ``UA1_CERTS`` skip a record that is refused and keep reading; they do not expect other errors."""

    trust = PersistentTrustStore(fixtures.trust_store(), tmp_path / "trust.json")
    records = StateRecords(js=None, identity=lambda: example_identity("worker-host-1", "test-worker-key-1", 3), trust=trust)

    with pytest.raises(FrameRefused) as refused:
        asyncio.run(records.take_trust_bytes("host.install_example.worker-host-9.1", _deeply_nested(), now=fixtures.NOW))

    assert refused.value.code == "malformed"


@pytest.mark.parametrize("attachments", ["[" + LONG_INTEGER + "]", "[" * DEEP_NESTING + "]" * DEEP_NESTING],
                         ids=["long-integer", "deep-nesting"])
def test_attachments_text_that_does_not_parse_is_reported_not_raised(attachments: str) -> None:
    items, error = coerce_attachment_items(attachments)

    assert items == [] and error is not None and error.startswith("attachments must be")

