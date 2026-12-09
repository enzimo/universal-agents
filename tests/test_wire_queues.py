"""A team's protocol 1 streams and consumers filled from the contract (custom_messages.wire.queues).

The live tests (installation authority, checkpoint streams) create these on nats-server; these
check that the contract's templates are filled for one team, with the instance's limits, and
that an agent's consumers sit where the account's partition mapping stores its messages.
"""

from __future__ import annotations

import copy
import json
import re
from pathlib import Path

import pytest
from nats.js.api import ConsumerConfig, StreamConfig

from custom_messages.wire.partitions import agent_partition, arrival_subject
from custom_messages.wire.queues import (
    PARTITION_COUNT_METADATA,
    QueueLimits,
    agent_consumers,
    consumer_agent,
    consumer_edge,
    delivery_advisory_consumers,
    delivery_advisory_max_bytes,
    delivery_advisory_stream_config,
    delivery_advisory_stream_name,
    delivery_advisory_subjects,
    edge_consumer,
    edge_stream_name,
    object_store_stream_config,
    object_store_streams,
    queue_stream_config,
    streams_set_aside,
    team_consumers,
    team_queue_streams,
)

TRANSPORT = json.loads((Path(__file__).resolve().parents[1]
                        / "contracts/messages/v1/generated/transport.json").read_text())
MIB = 1024 * 1024
LIMITS = QueueLimits(
    max_bytes={"partition": 16 * MIB, "pool": 128 * MIB, "edge": 64 * MIB, "team_services": 256 * MIB,
               "dead_letter": 32 * MIB, "blobs": 512 * MIB},
    max_messages_per_subject=8,
    replicas=3,
)


def _streams(team: str, count: int) -> dict:
    return {stream.name: stream for stream in team_queue_streams(TRANSPORT, team, count)}


def _matches(pattern: str, subject: str) -> bool:
    """NATS subject matching: * is one token, > the rest."""

    want, have = pattern.split("."), subject.split(".")
    for index, token in enumerate(want):
        if token == ">":
            return len(have) > index
        if index >= len(have) or token not in ("*", have[index]):
            return False
    return len(want) == len(have)


def test_a_team_has_one_partition_stream_per_partition_and_the_four_others() -> None:
    streams = team_queue_streams(TRANSPORT, "team_a", 7)
    partitions = [stream for stream in streams if stream.partition is not None]

    assert sorted(stream.name for stream in streams) == sorted([
        *(f"UA1_PART_team_a~{partition}" for partition in range(7)),
        "UA1_POOL_WORK_team_a", "UA1_EDGE_WORK_team_a", "UA1_TEAM_WORK_team_a", "UA1_DLQ_team_a"])
    assert [(stream.name, stream.partition) for stream in partitions] == [
        (f"UA1_PART_team_a~{partition}", partition) for partition in range(7)]
    assert {stream.name: (stream.kind, stream.setting) for stream in streams if stream.partition in (None, 6)} == {
        "UA1_PART_team_a~6": ("partition", "transport.queues.max_bytes.partition"),
        "UA1_POOL_WORK_team_a": ("pool", "transport.queues.max_bytes.pool"),
        "UA1_EDGE_WORK_team_a": ("edge", "transport.queues.max_bytes.edge"),
        "UA1_TEAM_WORK_team_a": ("team_services", "transport.queues.max_bytes.team_services"),
        "UA1_DLQ_team_a": ("dead_letter", "transport.queues.max_bytes.dead_letter")}
    assert len(team_queue_streams(TRANSPORT, "team_a", 96)) == 100


def test_a_teams_streams_set_aside_their_size_kinds_limit_once_each() -> None:
    """The one total the authority's refusals and the gateway's room warning use (C06 of its plan review)."""

    assert streams_set_aside(team_queue_streams(TRANSPORT, "team_a", 7), LIMITS.max_bytes) == (
        7 * 16 * MIB + 128 * MIB + 64 * MIB + 256 * MIB + 32 * MIB)
    assert streams_set_aside((), LIMITS.max_bytes) == 0


def test_a_partition_stream_has_the_contracts_settings_the_limits_and_its_count() -> None:
    stream = _streams("team_a", 7)["UA1_PART_team_a~3"]

    config = queue_stream_config(TRANSPORT, stream, LIMITS)

    assert config == {
        "name": "UA1_PART_team_a~3",
        "subjects": ["ua.v1.team_a.*.work.agent.*.3", "ua.v1.team_a.*.work.control.*.3"],
        "retention": "workqueue", "storage": "file", "max_age": 604860, "duplicate_window": 120,
        "max_consumers": 1024, "max_msg_size": 263168, "discard": "new",
        "max_bytes": 16 * MIB, "max_msgs_per_subject": 8, "discard_new_per_subject": True,
        "num_replicas": 3, "metadata": {PARTITION_COUNT_METADATA: "7"},
    }
    sent = StreamConfig(**config).as_dict()  # nats-py takes every field; times go to the server in nanoseconds
    assert (sent["max_age"], sent["duplicate_window"]) == (604860 * 10**9, 120 * 10**9)


def test_the_dead_letter_stream_keeps_its_fixed_cap_and_replaces_rather_than_refuses_per_subject() -> None:
    dead_letters = _streams("team_a", 7)["UA1_DLQ_team_a"]

    config = queue_stream_config(TRANSPORT, dead_letters, LIMITS)

    assert config == {
        "name": "UA1_DLQ_team_a", "subjects": ["ua.v1.team_a.*.dlq.>"], "retention": "limits", "storage": "file",
        "max_age": 2592060, "max_msg_size": 263168, "max_consumers": 16, "max_msgs_per_subject": 1,
        "discard": "new", "max_bytes": 32 * MIB, "num_replicas": 3,
    }
    StreamConfig(**config).as_dict()


def test_every_stream_takes_its_kinds_limit_and_only_partition_streams_take_the_cap() -> None:
    for stream in team_queue_streams(TRANSPORT, "team_b", 7):
        config = queue_stream_config(TRANSPORT, stream, LIMITS)
        assert config["max_bytes"] == LIMITS.max_bytes[stream.kind]
        assert config["discard"] == "new"
        assert config.get("discard_new_per_subject", False) is (stream.partition is not None)
        assert all(subject.startswith("ua.v1.team_b.") for subject in config["subjects"])


def test_a_partition_stream_records_the_count_its_team_was_listed_with() -> None:
    """The count comes from one place: the listing that gave the stream its partition number."""

    config = queue_stream_config(TRANSPORT, _streams("team_a", 96)["UA1_PART_team_a~50"], LIMITS)

    assert config["metadata"] == {PARTITION_COUNT_METADATA: "96"}
    assert {stream.partitions for stream in team_queue_streams(TRANSPORT, "team_a", 96)} == {96}


def test_every_stream_of_the_contract_is_listed_even_one_no_class_names() -> None:
    transport = copy.deepcopy(TRANSPORT)
    transport["streams"]["UA1_EXTRA_{team}"] = {**transport["streams"]["UA1_POOL_WORK_{team}"],
                                               "subjects": ["ua.v1.{team}.*.work.extra"]}

    names = [stream.name for stream in team_queue_streams(transport, "team_a", 7)]

    assert "UA1_EXTRA_team_a" in names and len(names) == len(set(names)) == 7 + 5


def test_a_contract_field_this_version_cannot_apply_is_refused_rather_than_left_out() -> None:
    transport = copy.deepcopy(TRANSPORT)
    transport["streams"]["UA1_POOL_WORK_{team}"]["max_msgs"] = 1000
    pool = next(stream for stream in team_queue_streams(transport, "team_a", 7) if stream.kind == "pool")

    with pytest.raises(ValueError, match=r"UA1_POOL_WORK_\{team\} has contract fields .*\['max_msgs'\]"):
        queue_stream_config(transport, pool, LIMITS)


def test_a_missing_size_kind_names_its_setting() -> None:
    limits = QueueLimits(max_bytes={"partition": 16 * MIB}, max_messages_per_subject=8)
    edge = next(stream for stream in team_queue_streams(TRANSPORT, "team_a", 7) if stream.kind == "edge")

    with pytest.raises(ValueError, match="UA1_EDGE_WORK_team_a: transport.queues.max_bytes.edge is missing"):
        queue_stream_config(TRANSPORT, edge, limits)


@pytest.mark.parametrize(("wrong", "setting"), [
    ({"max_messages_per_subject": 0}, "transport.queues.max_messages_per_subject"),
    ({"replicas": True}, "transport.replicas"),
    ({"replicas": 0}, "transport.replicas"),  # NATS reads 0 as 1, so the stream would differ at every start
    ({"max_bytes": {"partition": 0}}, "transport.queues.max_bytes.partition"),
])
def test_limits_nats_would_refuse_are_refused_first_naming_their_setting(wrong: dict, setting: str) -> None:
    values = {"max_bytes": {"partition": MIB}, "max_messages_per_subject": 1, **wrong}
    with pytest.raises(ValueError, match=f"^{re.escape(setting)} is a whole number of at least 1"):
        QueueLimits(**values)


@pytest.mark.parametrize("count", [0, 129])
def test_a_partition_count_outside_the_contracts_range_is_refused(count: int) -> None:
    with pytest.raises(ValueError):
        team_queue_streams(TRANSPORT, "team_a", count)


@pytest.mark.parametrize("team", ["team.a", "team_*", "team>", "_probe", "t" * 25, ""])
def test_a_team_id_that_is_not_one_subject_token_is_refused(team: str) -> None:
    with pytest.raises(ValueError, match="is not a protocol 1 team id"):
        team_queue_streams(TRANSPORT, team, 7)
    with pytest.raises(ValueError, match="is not a protocol 1 team id"):
        team_consumers(TRANSPORT, team)


def test_the_team_services_and_dead_letter_consumers_exist_once_per_team() -> None:
    consumers = team_consumers(TRANSPORT, "team_a")

    assert sorted((consumer.stream, consumer.config) for consumer in consumers) == sorted([
        ("UA1_TEAM_WORK_team_a", {"name": "team~team_a", "durable_name": "team~team_a",
                                  "filter_subject": "ua.v1.team_a.*.work.team", "ack_policy": "explicit",
                                  "ack_wait": 60, "max_deliver": 20}),
        ("UA1_DLQ_team_a", {"name": "dlq~team_a", "durable_name": "dlq~team_a",
                            "filter_subject": "ua.v1.team_a.*.dlq.notice.*", "ack_policy": "explicit",
                            "ack_wait": 60, "max_deliver": 20}),
    ], key=str)
    for consumer in consumers:
        ConsumerConfig(**consumer.config).as_dict()


@pytest.mark.parametrize("count", [1, 7, 96, 128])
def test_an_agents_consumers_read_where_the_account_mapping_stores_its_messages(count: int) -> None:
    for agent in ("researcher-2", "a", "A" * 32, "lead_0"):
        partition = agent_partition("team_a", agent, count)
        consumers = {consumer.name: consumer for consumer in agent_consumers(TRANSPORT, "team_a", agent, count)}
        assert set(consumers) == {f"agent~{agent}", f"control~{agent}"}
        inbox, control = consumers[f"agent~{agent}"], consumers[f"control~{agent}"]
        stream = _streams("team_a", count)[f"UA1_PART_team_a~{partition}"]
        subjects = queue_stream_config(TRANSPORT, stream, QueueLimits(
            max_bytes={"partition": MIB}, max_messages_per_subject=1))["subjects"]

        assert (inbox.stream, control.stream) == (stream.name, stream.name) == (f"UA1_PART_team_a~{partition}",) * 2
        for consumer, address, other in ((inbox, "work.agent", "work.control"), (control, "work.control", "work.agent")):
            stored = arrival_subject(f"ua.v1.team_a.gateway-1.{address}.{agent}", count)
            assert _matches(consumer.config["filter_subject"], stored)
            assert any(_matches(subject, stored) for subject in subjects)
            assert not _matches(consumer.config["filter_subject"], arrival_subject(
                f"ua.v1.team_a.gateway-1.{other}.{agent}", count))
            assert not _matches(consumer.config["filter_subject"], arrival_subject(
                f"ua.v1.team_b.gateway-1.{address}.{agent}", count))


@pytest.mark.parametrize("agent", ["agent.x", "x*", "", "a" * 33])
def test_an_agent_id_that_is_not_one_subject_token_is_refused(agent: str) -> None:
    with pytest.raises(ValueError, match="is not a protocol 1 agent id"):
        agent_consumers(TRANSPORT, "team_a", agent, 7)


@pytest.mark.parametrize(("name", "agent"), [
    ("agent~researcher-2", "researcher-2"), ("control~researcher-2", "researcher-2"), ("control~A", "A"),
    ("agent~", None), ("control~", None), ("team~team_a", None), ("dlq~team_a", None), ("pool~team_a~writers", None),
    ("agent~a~b", None), ("agents~x", None), ("x" + "agent~y", None), ("agent~" + "a" * 33, None),
])
def test_an_agent_consumers_name_gives_its_agent_and_any_other_name_none(name: str, agent: str | None) -> None:
    assert consumer_agent(TRANSPORT, name) == agent


def test_every_agent_consumer_name_reads_back_to_its_agent() -> None:
    for consumer in agent_consumers(TRANSPORT, "team_a", "writer-9", 96):
        assert consumer_agent(TRANSPORT, consumer.name) == "writer-9"


def test_edge_consumer_fills_team_and_edge_and_refuses_bad_ids() -> None:
    consumer = edge_consumer(TRANSPORT, "team_a", "gateway-web")
    assert consumer.stream == "UA1_EDGE_WORK_team_a"
    assert consumer.name == "edge~team_a~gateway-web"
    assert consumer.config == {
        "name": "edge~team_a~gateway-web",
        "durable_name": "edge~team_a~gateway-web",
        "filter_subject": "ua.v1.team_a.*.work.edge.gateway-web",
        "ack_wait": 60,
        "max_deliver": 20,
        "ack_policy": "explicit",
    }
    assert edge_stream_name(TRANSPORT, "team_a") == "UA1_EDGE_WORK_team_a"
    assert consumer_edge(TRANSPORT, "team_a", consumer.name) == "gateway-web"
    assert consumer_edge(TRANSPORT, "team_b", consumer.name) is None
    assert consumer_edge(TRANSPORT, "team_a", "edge~team_a~") is None
    assert consumer_edge(TRANSPORT, "team_a", "edge~team_a~bad.edge") is None
    assert consumer_edge(TRANSPORT, "team_a", "team~team_a") is None
    ConsumerConfig(**consumer.config).as_dict()
    assert consumer_agent(TRANSPORT, consumer.name) is None
    assert _matches(consumer.config["filter_subject"], "ua.v1.team_a.lead-host.work.edge.gateway-web")
    assert not _matches(consumer.config["filter_subject"], "ua.v1.team_a.lead-host.work.edge.gateway-chat")
    assert not _matches(consumer.config["filter_subject"], "ua.v1.team_b.lead-host.work.edge.gateway-web")
    for bad_edge in ("", "edge.x", "edge*", "edge~1", "a" * 65):
        with pytest.raises(ValueError, match="is not a protocol 1 edge id"):
            edge_consumer(TRANSPORT, "team_a", bad_edge)


def test_object_store_streams_and_config_carry_contract_bounds_and_refuse_unknown_fields() -> None:
    [blobs_stream] = object_store_streams(TRANSPORT)
    assert (blobs_stream.name, blobs_stream.template, blobs_stream.team, blobs_stream.kind, blobs_stream.setting) == (
        "OBJ_UA1_BLOBS",
        "UA1_BLOBS",
        None,
        "blobs",
        "transport.queues.max_bytes.blobs",
    )
    config = object_store_stream_config(TRANSPORT, blobs_stream, LIMITS)
    assert config == {
        "name": "OBJ_UA1_BLOBS",
        "subjects": ["$O.UA1_BLOBS.C.>", "$O.UA1_BLOBS.M.>"],
        "allow_rollup_hdrs": False,
        "deny_delete": True,
        "deny_purge": False,
        "storage": "file",
        "max_consumers": 64,
        "discard": "new",
        "max_bytes": 512 * MIB,
        "num_replicas": 3,
    }
    StreamConfig(**config).as_dict()

    missing_limit = QueueLimits(max_bytes={"partition": 16 * MIB}, max_messages_per_subject=8)
    with pytest.raises(ValueError, match="OBJ_UA1_BLOBS: transport.queues.max_bytes.blobs is missing"):
        object_store_stream_config(TRANSPORT, blobs_stream, missing_limit)

    mutated = copy.deepcopy(TRANSPORT)
    mutated["object_store_stream"]["max_msgs"] = 500
    with pytest.raises(ValueError, match=r"object_store_stream has contract fields .*\['max_msgs'\]"):
        object_store_stream_config(mutated, blobs_stream, LIMITS)


def test_delivery_advisory_stream_and_disjoint_consumers_cover_every_work_stream() -> None:
    """F1: Per-team workqueue advisory stream lists every work stream and splits cleanly across team_services and authority."""

    assert delivery_advisory_stream_name(TRANSPORT, "team_a") == "UA1_DLQ_ADVISORY_team_a"
    assert delivery_advisory_max_bytes(TRANSPORT) == 1048576

    cfg = delivery_advisory_stream_config(TRANSPORT, "team_a", 4, LIMITS)
    assert cfg["name"] == "UA1_DLQ_ADVISORY_team_a"
    assert cfg["retention"] == "workqueue"
    assert cfg["discard"] == "new"
    assert cfg["max_age"] == 604860
    assert cfg["max_bytes"] == 1048576
    assert cfg["num_replicas"] == 3
    prefix = "$JS.EVENT.ADVISORY.CONSUMER.MAX_DELIVERIES"
    expected_team_subjects = [
        *(f"{prefix}.UA1_PART_team_a~{idx}.*" for idx in range(4)),
        f"{prefix}.UA1_POOL_WORK_team_a.*",
        f"{prefix}.UA1_EDGE_WORK_team_a.*",
    ]
    expected_auth_subject = f"{prefix}.UA1_TEAM_WORK_team_a.*"
    expected_subjects = [*expected_team_subjects, expected_auth_subject]
    assert set(cfg["subjects"]) == set(expected_subjects)
    assert len(cfg["subjects"]) == len(expected_subjects)
    StreamConfig(**cfg).as_dict()

    consumers = {c.name: c for c in delivery_advisory_consumers(TRANSPORT, "team_a", 4)}
    assert set(consumers) == {"adv_team~team_a", "adv_auth~team_a"}
    ts_consumer = consumers["adv_team~team_a"]
    auth_consumer = consumers["adv_auth~team_a"]
    assert ts_consumer.stream == auth_consumer.stream == "UA1_DLQ_ADVISORY_team_a"
    assert ts_consumer.config["filter_subjects"] == expected_team_subjects
    assert "filter_subject" not in ts_consumer.config
    assert auth_consumer.config["filter_subject"] == expected_auth_subject
    assert "filter_subjects" not in auth_consumer.config
    assert set(ts_consumer.config["filter_subjects"]).isdisjoint({auth_consumer.config["filter_subject"]})
    assert set(delivery_advisory_subjects(TRANSPORT, "team_a", 4)) == set(expected_subjects)
    for consumer in consumers.values():
        assert consumer.config["max_deliver"] == -1
        ConsumerConfig(**consumer.config).as_dict()
