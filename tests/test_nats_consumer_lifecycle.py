from __future__ import annotations

from collections import Counter
from datetime import datetime, timedelta, timezone
import socket
from types import SimpleNamespace

import pytest

from custom_transport.nats_consumer_reconciler import NatsConsumerReconciler
from custom_transport.nats_consumer_state import consumer_listening_state
from custom_transport.nats_pull import CONSUMER_METADATA_SCHEMA
from custom_transport.subjects import NatsSubjectMapper
from scripts.reconcile_nats_consumers import resolve_reconciliation_team_id


def test_reconciler_rejects_an_unscoped_account() -> None:
    with pytest.raises(RuntimeError, match="Refusing to scan an unscoped"):
        resolve_reconciliation_team_id({}, environment={})


def _consumer_info(
    *,
    name: str,
    filter_subject: str,
    push_bound: bool | None = False,
    metadata: dict[str, str] | None = None,
    deliver_subject: str | None = None,
    age_seconds: float = 7200.0,
    num_ack_pending: int | None = 1,
    num_waiting: int | None = None,
):
    return SimpleNamespace(
        name=name,
        created=datetime.now(timezone.utc) - timedelta(seconds=age_seconds),
        config=SimpleNamespace(
            filter_subject=filter_subject,
            metadata=metadata,
            deliver_subject=deliver_subject,
        ),
        push_bound=push_bound,
        num_pending=3,
        num_ack_pending=num_ack_pending,
        num_waiting=num_waiting,
    )


class _PagedJetStream:
    def __init__(self, pages_by_stream) -> None:
        self.pages_by_stream = pages_by_stream
        self.offsets = []
        self.deleted = []

    async def consumers_info(self, stream_name, *, offset=0):
        self.offsets.append((stream_name, offset))
        consumers = self.pages_by_stream.get(stream_name, [])
        return consumers[offset : offset + 256]

    async def delete_consumer(self, stream_name, consumer_name):
        self.deleted.append((stream_name, consumer_name))


@pytest.mark.asyncio
async def test_legacy_reconciler_paginates_and_fails_closed() -> None:
    mapper = NatsSubjectMapper(team_id="team_test")
    legacy_consumers = []
    for index in range(257):
        agent_id = f"agent_id_{index:012x}"
        legacy_consumers.append(
            _consumer_info(
                name=mapper.durable_name(f"agent_{agent_id}"),
                filter_subject=mapper.agent_work_subject(agent_id),
            )
        )
    live_agent_id = "agent_id_ffffffffffff"
    legacy_consumers.append(
        _consumer_info(
            name=mapper.durable_name(f"agent_{live_agent_id}"),
            filter_subject=mapper.agent_work_subject(live_agent_id),
            push_bound=True,
        )
    )
    unknown_binding_id = "agent_id_eeeeeeeeeeee"
    legacy_consumers.append(
        _consumer_info(
            name=mapper.durable_name(f"agent_{unknown_binding_id}"),
            filter_subject=mapper.agent_work_subject(unknown_binding_id),
            push_bound=None,
            num_ack_pending=None,
        )
    )
    shared = _consumer_info(
        name=mapper.durable_name("workers_CodeWritingAgent"),
        filter_subject=mapper.named_type_work_subject("CodeWritingAgent"),
    )
    legacy_consumers.append(shared)
    managed_agent_id = "agent_id_dddddddddddd"
    legacy_consumers.append(
        _consumer_info(
            name=mapper.durable_name(f"agent_{managed_agent_id}"),
            filter_subject=mapper.agent_work_subject(managed_agent_id),
            metadata={
                "ua.managed": "true",
                "ua.schema": CONSUMER_METADATA_SCHEMA,
                "ua.team_id": "team_test",
                "ua.consumer_scope": "process",
                "ua.consumer_role": "agent_direct",
                "ua.owner_agent_id": managed_agent_id,
            },
        )
    )
    malformed_agent_id = "agent_id_cccccccccccc"
    legacy_consumers.append(
        _consumer_info(
            name=mapper.durable_name(f"agent_{malformed_agent_id}"),
            filter_subject=mapper.agent_work_subject(malformed_agent_id),
            metadata={
                "ua.managed": "true",
                "ua.schema": CONSUMER_METADATA_SCHEMA,
                "ua.team_id": "team_test",
                "ua.consumer_scope": "process",
                "ua.owner_agent_id": malformed_agent_id,
            },
        )
    )
    jetstream = _PagedJetStream({mapper.work_stream_name(): legacy_consumers})
    reconciler = NatsConsumerReconciler(
        jetstream=jetstream,
        mapper=mapper,
        stable_agent_ids={"agent_id_000000000001"},
    )

    result = await reconciler.reconcile(
        apply=True,
        minimum_age_seconds=3600.0,
    )

    assert result.scanned_count == 262
    assert result.deleted_count == 257
    assert len(jetstream.deleted) == 257
    assert (mapper.work_stream_name(), 256) in jetstream.offsets
    reasons = Counter(decision.reason for decision in result.decisions)
    assert reasons == {
        "abandoned_legacy_process_consumer": 256,
        "abandoned_managed_process_consumer": 1,
        "configured_stable_agent": 1,
        "live_subscription": 1,
        "listening_unknown": 1,
        "unmanaged_or_persistent": 2,
    }


def test_pull_consumers_are_live_while_a_receiver_asks_or_holds_messages() -> None:
    def pull(waiting, held):
        return _consumer_info(
            name="n", filter_subject="s", push_bound=None, num_waiting=waiting, num_ack_pending=held
        )

    assert consumer_listening_state(pull(1, 0)) is True
    assert consumer_listening_state(pull(0, 1)) is True
    assert consumer_listening_state(pull(0, 0)) is False
    # An unbound push consumer left from an earlier release is not listening.
    leftover = _consumer_info(name="n", filter_subject="s", push_bound=None, deliver_subject="d")
    assert consumer_listening_state(leftover) is False


def _closed_local_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]
