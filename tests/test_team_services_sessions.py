"""Session service decisions that need no NATS server (the live cases are in test_live_team_services.py)."""

from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timezone
from types import SimpleNamespace
from typing import Any, Optional

import pytest

from custom_messages.wire.models import SessionsOpenReplyAdapter
from custom_messages.wire.partitions import OWNED, RELEASED, agent_partition, partition_owner_key
from custom_messages.wire.refusals import FrameRefused
from custom_transport.protocol1.bucket_reads import BucketReadTimedOut
from custom_transport.protocol1.state_records import StoredRecord
from team_services.sessions import AGENT_SESSION, PARTITION_OWNER, PLACEMENT, SessionService, session_key

TEAM, INSTALLATION = "team_example", "install_example"
NOW = datetime(2026, 11, 12, 9, 0, tzinfo=timezone.utc)
BAD_KEY = session_key(INSTALLATION, TEAM, "s-lead-1")
# The longest ids the contract allows: installation 62, team 24 and session 64 characters.
LONG_INSTALLATION, LONG_TEAM = "i" * 62, "t" * 24


class _Records:
    """The bucket reads and writes ``SessionService`` uses: owned partitions for lead-host, bad session records."""

    def __init__(self, bad_keys: list[str], *, default_owner: Optional[str] = "lead-host") -> None:
        self.bad_keys = bad_keys
        self.default_owner = default_owner
        self.partition_owners: dict[str, Optional[StoredRecord]] = {}
        self.puts: list[tuple[str, str]] = []

    async def keys(self, record: str, prefix: str, *, team: Optional[str] = None) -> list[str]:
        return [key for key in self.bad_keys if key.startswith(prefix)] if record == AGENT_SESSION else []

    async def take_trust_record(self, record: str, key: str, *, now: datetime) -> bool:
        raise FrameRefused("invalid_body", "a trust record is stored under another key", at="/key")

    async def read_report(self, record: str, key: str, *, now: datetime, held: Any = None) -> Optional[StoredRecord]:
        if record == PARTITION_OWNER:
            if key in self.partition_owners:
                return self.partition_owners[key]
            if self.default_owner is None:
                return None
            team, _, part_str = key.partition(".partition.")
            body = SimpleNamespace(team=team, partition=int(part_str), state=OWNED, host=self.default_owner, host_epoch=1)
            return StoredRecord(
                1,
                SimpleNamespace(
                    body=body,
                    signer=SimpleNamespace(membership_epoch=1),
                    document=SimpleNamespace(sequence=1),
                    digest="default-owner",
                ),  # type: ignore[arg-type]
            )
        return None

    async def revision(self, record: str, key: str) -> int:
        return 0

    def signed(self, record: str, key: str, body: dict[str, Any], *, sequence: int, issued_at: datetime) -> dict:
        return {"key": key, "body": body}

    async def put(self, record: str, key: str, document: dict, *, last_revision: Optional[int] = None) -> int:
        self.puts.append((record, key))
        return len(self.puts)


def _service(records: _Records, installation: str = INSTALLATION) -> SessionService:
    trust = SimpleNamespace(add=lambda *_args, **_kwargs: True,
                            store=SimpleNamespace(agent_session=lambda *_args: None, contract_sha256="0" * 64))
    return SessionService(records, trust, installation, lambda: NOW)  # type: ignore[arg-type]


def _open(agent: str, agent_type: str, team: str = TEAM) -> Any:
    from custom_messages.wire.frame import ReplayKey, VerifiedFrame
    from custom_messages.wire.models import SessionsOpenBody

    certificate = SimpleNamespace(runtime="lead-host", agent_types=frozenset({"TeamArchitect", "researcher"}),
                                  roles=("lead_host", "worker_host"), session_limit=4, membership_epoch=1)
    body_dict = {"request_id": "open-1", "agent": agent, "agent_type": agent_type, "definition_sha256": "0" * 43}
    return VerifiedFrame(
        certificate=certificate,  # type: ignore[arg-type]
        frame=SimpleNamespace(kind="sessions.open", issuer=SimpleNamespace(team=team)),  # type: ignore[arg-type]
        body=SessionsOpenBody.model_validate(body_dict),
        session=None,
        authority=None,
        replay_key=ReplayKey(installation=INSTALLATION, runtime="lead-host", membership_epoch=1, message_id="open-1"),
        frame_digest="0" * 64,
        raw={"body": body_dict},
    )


def _sent_refusal(reply: dict[str, Any]) -> dict[str, Any]:
    """The refusal as the host would send it: it must fit the reply schema, or the host answers ``handler_failed``."""

    assert reply["outcome"] == "runtime_error"
    SessionsOpenReplyAdapter.validate_python(reply)
    return reply


@pytest.mark.asyncio
async def test_an_unverified_session_record_refuses_a_lead_by_key_and_leaves_workers_alone(caplog) -> None:
    records = _Records([BAD_KEY])
    service = _service(records)

    with caplog.at_level(logging.WARNING, logger="team_services.sessions"):
        refused = _sent_refusal(await service.open(_open("lead", "TeamArchitect")))  # type: ignore[arg-type]
    assert f"{BAD_KEY} (invalid_body)." in refused["message"]  # one record: nothing counted after it
    assert records.puts == []  # nothing placed or signed
    lines = [record.getMessage() for record in caplog.records]
    assert any("event=lead_session_record_unreadable" in line and f"key={BAD_KEY} code=invalid_body" in line
               for line in lines)
    assert any("event=agent_session_refused kind=sessions.open outcome=runtime_error" in line for line in lines)
    # On this path the record blocks; it is not reported as counting as absent.
    assert not any("event=team_services_record_refused" in line for line in lines)

    worker = await service.open(_open("researcher-1", "researcher"))  # type: ignore[arg-type]
    assert worker["outcome"] == "ok"
    assert worker["session"]["body"]["agent_role"] == "worker"


@pytest.mark.asyncio
async def test_many_unverified_session_records_with_the_longest_ids_still_fit_the_lead_refusal(caplog) -> None:
    keys = [session_key(LONG_INSTALLATION, LONG_TEAM, f"s-{letter * 32}-{'9' * 29}") for letter in "abcdef"]
    assert all(len(key.rsplit(".", 1)[1]) == 64 for key in keys)  # session ids at their longest
    records = _Records(keys)

    with caplog.at_level(logging.ERROR, logger="team_services.sessions"):
        reply = await _service(records, LONG_INSTALLATION).open(_open("lead", "TeamArchitect", LONG_TEAM))  # type: ignore[arg-type]
    message = _sent_refusal(reply)["message"]
    assert f"{keys[0]} (invalid_body) and 5 more, each logged as event=lead_session_record_unreadable." in message
    assert message.endswith("deletes it from the UA1_CERTS bucket.")
    assert records.puts == []
    # The log still names every key, one line each.
    logged = [record.getMessage() for record in caplog.records
              if "event=lead_session_record_unreadable" in record.getMessage()]
    assert all(any(f"key={key} code=invalid_body" in line for line in logged) for key in keys)


@pytest.mark.asyncio
async def test_a_session_key_longer_than_any_id_is_cut_so_the_lead_refusal_still_fits() -> None:
    # Any process with the team's NATS login can write a key under the prefix; keys are not checked ids.
    long_key = session_key(INSTALLATION, TEAM, "s-" + "x" * 600)
    reply = await _service(_Records([long_key, BAD_KEY])).open(_open("lead", "TeamArchitect"))  # type: ignore[arg-type]
    message = _sent_refusal(reply)["message"]
    assert len(message) == 500
    assert message.startswith(f"Stored session records do not verify: {long_key[:100]}")
    assert "… and 1 more, each logged as event=lead_session_record_unreadable." in message
    assert message.endswith("deletes it from the UA1_CERTS bucket.")


class _PlacementBucket(_Records):
    """A placement bucket that holds one placement and one partition ownership record, as step 2 will write."""

    def __init__(self) -> None:
        super().__init__([])
        self.placement_keys = [f"{TEAM}.lead", partition_owner_key(TEAM, 5)]
        self.placement_reads: list[str] = []

    async def keys(self, record: str, prefix: str, *, team: Optional[str] = None) -> list[str]:
        if record == PLACEMENT:
            return [key for key in self.placement_keys if key.startswith(prefix)]
        return await super().keys(record, prefix, team=team)

    async def read_report(self, record: str, key: str, *, now: datetime) -> Optional[StoredRecord]:
        if record == PLACEMENT:
            self.placement_reads.append(key)
            return None
        return await super().read_report(record, key, now=now)

    def writer(self) -> SimpleNamespace:
        return SimpleNamespace(certificate=SimpleNamespace(membership_epoch=1))


@pytest.mark.asyncio
async def test_placement_scans_never_read_a_partition_ownership_record_as_a_placement(caplog) -> None:
    caplog.set_level(logging.WARNING)
    records = _PlacementBucket()
    service = _service(records)

    assert await service._host_placements(TEAM, "lead-host") == []
    await service.maintain(TEAM)

    assert records.placement_reads and set(records.placement_reads) == {f"{TEAM}.lead"}
    assert "team_services_record_refused" not in caplog.text


class _SessionListingFails(_Records):
    """The lead runs on lead-host under a placement that verifies; listing the session records fails.

    Before bucket_reads such a listing could come back empty, and the lead's placement was
    then removed as abandoned (event=orphan_placement_removed). Now it raises.
    """

    def __init__(self, placements: list[str]) -> None:
        super().__init__([])
        self.placement_keys = placements
        self.deletes: list[tuple[str, str]] = []
        self.failing = True

    async def keys(self, record: str, prefix: str, *, team: Optional[str] = None) -> list[str]:
        if record == PLACEMENT:
            return [key for key in self.placement_keys if key.startswith(prefix)]
        if self.failing:
            raise BucketReadTimedOut("UA1_CERTS", f"$KV.UA1_CERTS.{prefix}>", [f"{prefix}s-lead-1"], 0)
        return []

    async def read_report(self, record: str, key: str, *, now: datetime, held: Any = None) -> Optional[StoredRecord]:
        if record == PARTITION_OWNER:
            return await super().read_report(record, key, now=now, held=held)
        if record != PLACEMENT or key not in self.placement_keys:
            return None
        body = SimpleNamespace(agent="lead", host="lead-host", placed_at="2026-11-12T08:00:00.000Z", handed_over=None)
        return StoredRecord(7, SimpleNamespace(body=body, signer=SimpleNamespace(membership_epoch=1)))  # type: ignore[arg-type]

    async def delete(self, record: str, key: str, *, last_revision: Optional[int] = None) -> bool:
        self.deletes.append((record, key))
        return True

    def writer(self) -> SimpleNamespace:
        return SimpleNamespace(certificate=SimpleNamespace(membership_epoch=1))


@pytest.mark.asyncio
async def test_a_failed_session_listing_removes_no_placement(caplog) -> None:
    records = _SessionListingFails([f"{TEAM}.lead"])
    service = _service(records)

    with caplog.at_level(logging.INFO):
        with pytest.raises(BucketReadTimedOut):
            await service.maintain(TEAM)  # logged and tried again by team_services.process._maintain
        with pytest.raises(BucketReadTimedOut):
            await service._remove_orphan_placements(TEAM)  # maintenance's last step, on its own
        with pytest.raises(BucketReadTimedOut):
            await service.open(_open("researcher-1", "researcher"))  # type: ignore[arg-type]  # answered handler_failed
    assert records.deletes == [] and records.puts == []
    assert "orphan_placement_removed" not in caplog.text and "agent_session_opened" not in caplog.text


@pytest.mark.asyncio
async def test_a_failed_session_listing_opens_no_lead() -> None:
    records = _SessionListingFails([])  # no placement, so only the lead check lists the sessions
    service = _service(records)

    with pytest.raises(BucketReadTimedOut):
        await service.open(_open("lead", "TeamArchitect"))  # type: ignore[arg-type]
    assert records.puts == []

    records.failing = False  # the same team with a listing that ends: the lead opens
    opened = await service.open(_open("lead", "TeamArchitect"))  # type: ignore[arg-type]
    assert opened["outcome"] == "ok" and opened["session"]["body"]["agent_role"] == "lead"


@pytest.mark.asyncio
async def test_sessions_open_refuses_unowned_foreign_and_released_partitions(caplog) -> None:
    """A2: sessions.open refuses unowned, foreign-owned, and released partitions with partition_not_owned."""

    part = agent_partition(TEAM, "researcher-1")
    pkey = partition_owner_key(TEAM, part)

    # 1. Unowned partition (absent record)
    records_unowned = _Records([], default_owner=None)
    with caplog.at_level(logging.WARNING, logger="team_services.sessions"):
        reply = await _service(records_unowned).open(_open("researcher-1", "researcher"))  # type: ignore[arg-type]
    SessionsOpenReplyAdapter.validate_python(reply)
    assert reply["outcome"] == "partition_not_owned"
    assert reply["partition"] == part
    assert records_unowned.puts == []

    # 2. Foreign-owned partition
    records_foreign = _Records([], default_owner=None)
    records_foreign.partition_owners[pkey] = StoredRecord(
        1,
        SimpleNamespace(
            body=SimpleNamespace(team=TEAM, partition=part, state=OWNED, host="worker-host-2", host_epoch=1),
            signer=SimpleNamespace(membership_epoch=1),
            document=SimpleNamespace(sequence=1),
            digest="foreign-owner",
        ),  # type: ignore[arg-type]
    )
    reply_foreign = await _service(records_foreign).open(_open("researcher-1", "researcher"))  # type: ignore[arg-type]
    SessionsOpenReplyAdapter.validate_python(reply_foreign)
    assert reply_foreign["outcome"] == "partition_not_owned"
    assert reply_foreign["partition"] == part
    assert records_foreign.puts == []

    # 3. Released partition (handover in progress)
    records_released = _Records([], default_owner=None)
    records_released.partition_owners[pkey] = StoredRecord(
        2,
        SimpleNamespace(
            body=SimpleNamespace(team=TEAM, partition=part, state=RELEASED, host="lead-host", host_epoch=1),
            signer=SimpleNamespace(membership_epoch=1),
            document=SimpleNamespace(sequence=2),
            digest="released-owner",
        ),  # type: ignore[arg-type]
    )
    reply_released = await _service(records_released).open(_open("researcher-1", "researcher"))  # type: ignore[arg-type]
    SessionsOpenReplyAdapter.validate_python(reply_released)
    assert reply_released["outcome"] == "partition_not_owned"
    assert reply_released["partition"] == part
    assert records_released.puts == []


@pytest.mark.asyncio
async def test_concurrent_release_and_sessions_open_cannot_place_agent_in_released_partition() -> None:
    """A2 / CR-2: partition release and sessions.open share _changing so an open never lands in a released partition."""

    part = agent_partition(TEAM, "researcher-1")
    pkey = partition_owner_key(TEAM, part)
    release_entered = asyncio.Event()
    proceed_release = asyncio.Event()

    records = _Records([], default_owner="lead-host")
    service = _service(records)

    async def release_under_shared_lock() -> None:
        async with service._changing:
            release_entered.set()
            await proceed_release.wait()
            records.partition_owners[pkey] = StoredRecord(
                2,
                SimpleNamespace(
                    body=SimpleNamespace(team=TEAM, partition=part, state=RELEASED, host="lead-host", host_epoch=1),
                    signer=SimpleNamespace(membership_epoch=1),
                    document=SimpleNamespace(sequence=2),
                    digest="released-owner",
                ),  # type: ignore[arg-type]
            )

    release_task = asyncio.create_task(release_under_shared_lock())
    await release_entered.wait()
    open_task = asyncio.create_task(service.open(_open("researcher-1", "researcher")))  # type: ignore[arg-type]
    await asyncio.sleep(0.02)
    assert not open_task.done()  # blocked on the shared mutation lock
    proceed_release.set()

    await release_task
    reply = await open_task
    SessionsOpenReplyAdapter.validate_python(reply)
    assert reply["outcome"] == "partition_not_owned"
    assert reply["partition"] == part
    assert records.puts == []


@pytest.mark.asyncio
async def test_sign_placements_again_emits_debug_per_key_and_one_info_summary(caplog) -> None:
    """A2: _sign_placements_again logs per-key at DEBUG, emits one INFO summary when count > 0 (also on partial failure), and zero INFO when count == 0."""

    class _ResignRecords(_Records):
        def __init__(self, epochs_by_key: dict[str, int], *, current_epoch: int, fail_on_key: Optional[str] = None) -> None:
            super().__init__([])
            self.epochs_by_key = epochs_by_key
            self.current_epoch = current_epoch
            self.fail_on_key = fail_on_key

        def writer(self) -> SimpleNamespace:
            return SimpleNamespace(certificate=SimpleNamespace(membership_epoch=self.current_epoch))

        async def keys(self, record: str, prefix: str, *, team: Optional[str] = None) -> list[str]:
            if record == PLACEMENT:
                return [k for k in self.epochs_by_key if k.startswith(prefix)]
            return []

        async def read_report(self, record: str, key: str, *, now: datetime, held: Any = None) -> Optional[StoredRecord]:
            if record != PLACEMENT or key not in self.epochs_by_key:
                return None
            ep = self.epochs_by_key[key]
            return StoredRecord(
                10,
                SimpleNamespace(
                    signer=SimpleNamespace(membership_epoch=ep),
                    document=SimpleNamespace(sequence=5, body={"team": TEAM, "agent": key.split(".", 1)[1]}),
                ),  # type: ignore[arg-type]
            )

        async def put(self, record: str, key: str, document: dict, *, last_revision: Optional[int] = None) -> int:
            if self.fail_on_key == key:
                raise RuntimeError("transient kv failure mid-pass")
            return await super().put(record, key, document, last_revision=last_revision)

    # 1. Re-signs 3 placements from epochs 1 and 2 under epoch 3 -> 3 DEBUG lines, 1 INFO summary.
    rec1 = _ResignRecords(
        {f"{TEAM}.a1": 2, f"{TEAM}.a2": 1, f"{TEAM}.a3": 2, f"{TEAM}.a4": 3},
        current_epoch=3,
    )
    with caplog.at_level(logging.DEBUG, logger="team_services.sessions"):
        await _service(rec1)._sign_placements_again(TEAM)
    info_lines = [r.getMessage() for r in caplog.records if r.levelno == logging.INFO]
    debug_lines = [r.getMessage() for r in caplog.records if r.levelno == logging.DEBUG]
    assert len(info_lines) == 1
    assert "event=placements_signed_again" in info_lines[0]
    assert "count=3" in info_lines[0]
    assert "previous_epochs=1,2" in info_lines[0]
    assert "membership_epoch=3" in info_lines[0]
    assert sum(1 for m in debug_lines if "event=placement_signed_again" in m) == 3

    # 2. Zero placements needing re-sign -> zero INFO lines.
    caplog.clear()
    rec_zero = _ResignRecords({f"{TEAM}.a1": 3, f"{TEAM}.a2": 3}, current_epoch=3)
    with caplog.at_level(logging.DEBUG, logger="team_services.sessions"):
        await _service(rec_zero)._sign_placements_again(TEAM)
    assert [r for r in caplog.records if r.levelno == logging.INFO] == []

    # 3. Partial-pass failure after first placement -> finally still emits INFO summary with count=1.
    caplog.clear()
    rec_partial = _ResignRecords({f"{TEAM}.a1": 1, f"{TEAM}.a2": 2}, current_epoch=3, fail_on_key=f"{TEAM}.a2")
    with caplog.at_level(logging.DEBUG, logger="team_services.sessions"):
        with pytest.raises(RuntimeError, match="transient kv failure mid-pass"):
            await _service(rec_partial)._sign_placements_again(TEAM)
    partial_infos = [r.getMessage() for r in caplog.records if r.levelno == logging.INFO]
    assert len(partial_infos) == 1
    assert "event=placements_signed_again" in partial_infos[0]
    assert "count=1" in partial_infos[0]
    assert "previous_epochs=1" in partial_infos[0]
    assert "membership_epoch=3" in partial_infos[0]
