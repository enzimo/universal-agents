"""The protocol 1 message contract and its Python implementation agree.

Sources are in contracts/messages/v1; ``scripts/export_message_contract.py``
generates the rest and signs the examples. These tests check that the generated
files are current, that schemas stay within the documented subset, that every valid
example is accepted and every invalid one refused with its named code at its named
place, that the trust store accepts only records that chain to an authority, and
that the signing vectors re-sign to the same bytes.
"""

from __future__ import annotations

import base64
import copy
import dataclasses
import hashlib
import importlib.util
import json
import pickle
import re
from copy import deepcopy
from datetime import timedelta
from pathlib import Path

import pytest
import rfc8785
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat
from jsonschema import Draft202012Validator, ValidationError as SchemaError, validators
from pydantic import ValidationError
from referencing import Registry
from referencing.jsonschema import DRAFT202012

from custom_messages.contracts.access_v2 import MESSAGE_CONTEXT_ID_PREFIX, SCHEDULE_RUN_ID_PREFIX
from custom_messages.enums import ChangeRecordKind, ChangeRefusal
from custom_messages.wire import canonical, frame as wire_frame, kinds, models, topology, trust as wire_trust
from custom_messages.wire.authority_bindings import UNVOUCHED_RUN_CONTEXT_PREFIX
from custom_messages.wire.canonical import CanonicalJsonError
from custom_messages.wire.frame import (
    FrameRefused,
    b64url,
    b64url_decode,
    body_model,
    expected_idempotency_key,
    format_timestamp,
    idempotency_key,
    sign_authority_token,
    sign_frame,
    signing_bytes,
    verify_frame,
)
from custom_messages.wire.partitions import every_partition, owned_partitions
from custom_messages.wire.permissions import HostPlacement, host_permissions, host_subjects
from custom_messages.wire.trust import TrustStore, ed25519_public_key, sign_state, state_signing_bytes
from custom_messages.wire.values import parse_timestamp
from id_generation import RANDOM_ID_SUFFIX_LENGTH
from tests import message_contract_support as fixtures
from tests.message_contract_support import longest_id

ROOT = Path(__file__).resolve().parents[1]
CONTRACT = ROOT / "contracts" / "messages" / "v1"
EXAMPLES = CONTRACT / "examples"
SCHEMA_BASE = "https://universal-agents.local/contracts/messages/v1/schemas/"
SKEW = timedelta(seconds=kinds.CLOCK_SKEW_SECONDS)


def _exporter():
    spec = importlib.util.spec_from_file_location("export_message_contract", ROOT / "scripts" / "export_message_contract.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


EXPORT = _exporter()
_SCHEMAS_ONCE = pickle.dumps(EXPORT.load_schemas())


def loaded_schemas() -> dict[str, dict]:
    """The contract's schemas, loaded and checked once; each call returns its own copy to change.

    ``EXPORT.load_schemas`` checks some 300 schemas in over two seconds, always with the same result.
    """

    return pickle.loads(_SCHEMAS_ONCE)


REGISTRY = json.loads((CONTRACT / "generated" / "registry.json").read_text(encoding="utf-8"))


def schema_registry() -> Registry:
    """Every contract schema, as draft 2020-12 resources.

    ``$schema`` is dropped so that jsonschema keeps the contract's validator
    (``ContractValidator``) when it follows a ``$ref``; with the key present it
    switches back to the stock draft 2020-12 validator.
    """

    resources = []
    for path in (CONTRACT / "schemas").rglob("*.schema.json"):
        schema = json.loads(path.read_text(encoding="utf-8"))
        assert schema.pop("$schema") == "https://json-schema.org/draft/2020-12/schema"
        resources.append((schema["$id"], DRAFT202012.create_resource(schema)))
    return Registry().with_resources(resources)


SCHEMAS = schema_registry()


def _end_anchored_pattern(validator, pattern, instance, schema):
    """``pattern`` as the README defines it: ``$`` is the end of the value.

    Python's ``re`` also lets ``$`` match before a final newline, so the plain
    jsonschema validator would accept ``"x\n"`` where every other engine refuses it.
    The subset checker guarantees the pattern ends with its only ``$``.
    """

    if validator.is_type(instance, "string") and not re.search(pattern[:-1] + r"\Z", instance):
        yield SchemaError(f"{instance!r} does not match {pattern!r}")


ContractValidator = validators.extend(Draft202012Validator, {"pattern": _end_anchored_pattern})


def validator(schema_file: str) -> Draft202012Validator:
    return ContractValidator({"$ref": SCHEMA_BASE + schema_file}, registry=SCHEMAS)


def body_schema_file(kind: str) -> str:
    if kind in REGISTRY["kinds"]:
        return REGISTRY["kinds"][kind]["body"]
    return REGISTRY["kinds"][kind.removesuffix(".reply")]["reply"]["body"]


def checked(kind: str, body: dict):
    """A workflow body survives both language-neutral validation and a generated-model round trip."""

    validator(body_schema_file(kind)).validate(body)
    adapter, _ = body_model(kind)
    result = adapter.validate_python(body)
    assert adapter.dump_python(result, mode="json", exclude_none=True, by_alias=True) == body
    return result


def valid_examples() -> list[Path]:
    return sorted((EXAMPLES / "valid").rglob("*.json"))


def invalid_examples() -> list[Path]:
    return sorted((EXAMPLES / "invalid").glob("*.json"))


def pointed(document: dict, pointer: str):
    value = document
    for step in pointer[1:].split("/"):
        if not isinstance(value, dict) or step not in value:
            return None
        value = value[step]
    return value


def registry_key(frame: dict) -> str:
    """The README's key rule, written out here: the kind, a colon, and the digest of the listed values.

    A reply's single part is its request's key; a copy adds its audience target.
    """

    kind = frame["kind"]
    if kind.endswith(".reply"):
        parts = [fixtures.answered_request(frame).idempotency_key]
    else:
        entry = REGISTRY["kinds"][kind]
        parts = [pointed(frame, pointer) for pointer in entry["idempotency"]]
        if frame["audience"]["target"] in {EXPORT.audience_target(address) for address in entry.get("copy_to", [])}:
            parts.append(frame["audience"]["target"])
    return f"{kind}:{b64url(hashlib.sha256(rfc8785.dumps(parts)).digest())}"


def invalid_case(path: Path) -> tuple[dict, bytes]:
    case = json.loads(path.read_text(encoding="utf-8"))
    data = case["frame_text"].encode("utf-8")
    if "pad_to_bytes" in case:
        data += b" " * (case["pad_to_bytes"] - len(data))
    return case, data


def signed_example(kind: str = "task.stop") -> dict:
    return fixtures.example_frame(kind, "paused" if kind.endswith(".reply") else "basic")


def refusal(data: bytes, frame: dict, context: dict | None = None, **overrides) -> FrameRefused:
    with pytest.raises(FrameRefused) as refused:
        fixtures.verify(data, frame, context, **overrides)
    return refused.value


# -- generated files and the schema subset -----------------------------------------------------------

def test_generated_files_are_current() -> None:
    assert EXPORT.stale(EXPORT.render()) == []


def test_the_digest_covers_only_the_contracts_sources(tmp_path: Path) -> None:
    """README, "Versions": hidden files and other kinds of file never change the contract digest."""

    for name in ("README.md", "registry.yaml", "schemas/frame.schema.json", "generated/registry.json"):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text(name, encoding="utf-8")
    digest = EXPORT.contract_sha256({}, root=tmp_path)
    for name in (".DS_Store", "registry.yaml~", "notes.txt", ".editor/settings.json", "schemas/.frame.schema.json.swp"):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text("stray", encoding="utf-8")
    assert [path.relative_to(tmp_path).as_posix() for path in EXPORT.contract_sources(tmp_path)] == [
        "README.md", "registry.yaml", "schemas/frame.schema.json"]
    assert EXPORT.contract_sha256({}, root=tmp_path) == digest
    (tmp_path / "registry.yaml").write_text("registry.yaml\n", encoding="utf-8")
    assert EXPORT.contract_sha256({}, root=tmp_path) != digest
    attributes = (ROOT / ".gitattributes").read_text(encoding="utf-8")
    assert "contracts/messages/v1/** text eol=lf" in attributes


def test_the_seven_day_cut_off_and_the_one_day_revocations_record_are_pinned() -> None:
    """Owner decision 45 and the revocations record's day: a changed lifetime fails here instead of passing silently."""

    week, day = 7 * 24 * 3600, 24 * 3600
    assert TRANSPORT["classes"]["durable"]["max_expiry_seconds"] == week
    assert {entry["expiry_seconds"] for entry in REGISTRY["kinds"].values() if entry["class"] == "durable"} == {week}
    assert REGISTRY["authority_token_max_seconds"] == week
    records = REGISTRY["state_records"]
    assert (records["agent_session"]["max_lifetime_seconds"], records["block_list"]["max_lifetime_seconds"],
            records["revocations"]["max_lifetime_seconds"]) == (week, week, day)
    assert kinds.STATE_RECORDS["revocations"].max_lifetime_seconds == day


def test_the_compatibility_record_names_the_contract_by_its_digest() -> None:
    """README, "Versions": the SHA-256 of every source path and its bytes, in path order; informational for 1.0."""

    digest = hashlib.sha256()
    sources = sorted((path for path in CONTRACT.rglob("*") if path.is_file() and "generated" not in path.relative_to(CONTRACT).parts),
                     key=lambda path: path.relative_to(CONTRACT).as_posix().encode("utf-8"))
    assert CONTRACT / "README.md" in sources and CONTRACT / "registry.yaml" in sources
    for path in sources:
        data = path.read_bytes()
        digest.update(path.relative_to(CONTRACT).as_posix().encode("utf-8") + b"\0" + str(len(data)).encode() + b"\0" + data)
    record = json.loads((CONTRACT / "generated" / "compatibility.json").read_text(encoding="utf-8"))
    assert record["contract_sha256"] == digest.hexdigest()
    assert record["protocol"] == "1.11"
    assert record["accepts"]["label"] is None
    assert "informational" in record["accepts"]["contract_sha256"]
    assert "-pre" in record["accepts"]["contract_sha256"]


def test_released_digest_ledger_guards_released_labels(tmp_path: Path) -> None:
    """C02/C11: released labels lock only wire-defining files in data/schemas/message-contract/released.json."""

    record = json.loads((CONTRACT / "generated" / "compatibility.json").read_text(encoding="utf-8"))
    EXPORT.check_released_digest(record["protocol"], EXPORT.wire_shape_sha256())

    # Build a minimal contract tree under tmp_path to verify README/example edits pass while schema edits fail.
    copy_root = tmp_path / "contract"
    (copy_root / "schemas").mkdir(parents=True)
    (copy_root / "examples").mkdir(parents=True)
    (copy_root / "registry.yaml").write_text('protocol: "1.0"\n', encoding="utf-8")
    (copy_root / "transport.yaml").write_text("limits: {}\n", encoding="utf-8")
    (copy_root / "team-topologies.yaml").write_text("topologies: {}\n", encoding="utf-8")
    (copy_root / "schemas" / "frame.schema.json").write_text('{"type": "object"}\n', encoding="utf-8")
    (copy_root / "README.md").write_text("# Contract\n", encoding="utf-8")
    (copy_root / "examples" / "sample.json").write_text("{}\n", encoding="utf-8")

    initial_wire = EXPORT.wire_shape_sha256(root=copy_root)
    ledger = tmp_path / "released.json"
    ledger.write_text(json.dumps({"1.0": {"wire_sha256": initial_wire}}) + "\n", encoding="utf-8")
    EXPORT.check_released_digest("1.0", initial_wire, path=ledger)

    # Docs and example edits leave the locked wire digest unchanged and pass.
    (copy_root / "README.md").write_text("# Contract (clarified)\n", encoding="utf-8")
    (copy_root / "examples" / "sample.json").write_text('{"note": 1}\n', encoding="utf-8")
    assert EXPORT.wire_shape_sha256(root=copy_root) == initial_wire
    EXPORT.check_released_digest("1.0", EXPORT.wire_shape_sha256(root=copy_root), path=ledger)

    # Wire schema edits change wire_shape_sha256 and fail under the same released label.
    (copy_root / "schemas" / "frame.schema.json").write_text('{"type": "object", "title": "v2"}\n', encoding="utf-8")
    mutated_wire = EXPORT.wire_shape_sha256(root=copy_root)
    assert mutated_wire != initial_wire
    with pytest.raises(EXPORT.ContractError, match="Bump protocol"):
        EXPORT.check_released_digest("1.0", mutated_wire, path=ledger)
    with pytest.raises(EXPORT.ContractError, match="Bump protocol"):
        EXPORT.check_released_digest("1.0", mutated_wire, path=ledger, allow_unrecorded=True)

    # Pre-release labels are exempt; unrecorded released labels fail --check until recorded.
    EXPORT.check_released_digest("1.0-pre", mutated_wire, path=ledger)
    with pytest.raises(EXPORT.ContractError, match="not recorded"):
        EXPORT.check_released_digest("1.4", mutated_wire, path=ledger)
    EXPORT.check_released_digest("1.4", mutated_wire, path=ledger, allow_unrecorded=True)


def test_export_refuses_a_retry_key_based_on_an_optional_field() -> None:
    registry = deepcopy(REGISTRY)
    registry["kinds"]["tasks.steer"]["idempotency"] = ["/body/replied_message/author"]
    with pytest.raises(EXPORT.ContractError, match="is not supplied by every request"):
        EXPORT.check_registry(registry, EXPORT.load_yaml("transport.yaml"),
                              EXPORT.load_yaml("team-topologies.yaml"), loaded_schemas())


def closed(**properties) -> dict:
    return {"type": "object", "properties": properties, "required": [], "additionalProperties": False}


@pytest.mark.parametrize(
    ("schema", "problem"),
    [
        ({"type": "object", "properties": {"a": {"type": "string"}}}, "additionalProperties false"),
        ({"type": "number", "minimum": 0, "maximum": 1}, "outside the subset"),
        ({"type": ["string", "integer"]}, "outside the subset"),
        ({"type": "integer", "minimum": 0}, "within"),
        ({"type": "integer", "minimum": 0, "maximum": 2**53}, "within"),
        ({"type": "string", "format": "uuid"}, "outside the subset"),
        ({"type": "array", "items": {"type": "string"}, "uniqueItems": True}, "outside the subset"),
        ({"type": "array"}, "items"),
        ({"maxLength": 3}, "needs type string"),
        ({"$ref": "https://example.com/x.json"}, "local"),
        ({"oneOf": [closed(a={"type": "string"})]}, "const"),
        ({"oneOf": [closed(kind={"const": "a"}), closed(kind={"const": "b"})]}, "requires"),
        # Constraints the generated models would drop.
        ({"$ref": "#/$defs/x", "type": "string", "maxLength": 3}, "beside \\$ref"),
        ({"type": "string", "enum": ["a", "bb"], "maxLength": 1}, "beside enum"),
        ({"type": "integer", "enum": [1, 5], "maximum": 3}, "beside enum"),
        ({"type": "string", "enum": ["a", 1]}, "type string"),
        ({"const": None}, "never null"),
        ({**closed(p={"type": "string"}), "required": ["p", "q"]}, "does not define"),
        # A property named like a keyword is still a schema.
        (closed(properties={"type": "string", "pattern": "^(?=a)a$"}), "not portable"),
        (closed(**{"$defs": {"type": "string", "format": "uuid"}}), "outside the subset"),
    ],
)
def test_the_schema_subset_refuses_what_other_implementations_read_differently(schema, problem) -> None:
    with pytest.raises(EXPORT.ContractError, match=problem):
        EXPORT.check_subset("test.schema.json", schema, "")


@pytest.mark.parametrize("pattern", [
    "a+", "^a", "^a|b$", "^(?=a)a$", "^(?i)a$", "^(?P<n>a)$", "^(a)\\1$", "^\\d+$", "^\\w+$", "^\\s$",
    "^.+$", "^[[:alpha:]]$", "^a++$", "^\\Aa$", "^a\\b$", "^\\p{L}$", "^[a$", "^a$b$",
    # Braces that are not {n}, {n,} or {n,m}: Python reads {,n} as 0 to n, ECMAScript as text.
    "^[a-z]{,40000}$", "^a{}$", "^a{x}$", "^a{2,1}$", "^a}$", "^a{2}+$", "^{$",
    # A quantifier directly after another: Python refuses it, Pydantic's engine repeats the repetition.
    "^[a-z]{100}{1000}$", "^a{2}{3}$", "^a?{2}$", "^a**$", "^a+?{3}$", "^a{1,3}??$",
    # A quantifier with nothing to repeat.
    "^*a$", "^(?:a|+)$", "^(?:*)$",
    # A ] first in a class: a literal in Python, the end of an empty class ([] or [^]) in ECMAScript;
    # a ] outside a class, which ECMAScript's Unicode mode refuses.
    "^[]a]$", "^[^]a]$", "^[a]]$", "^a]$",
    # Repetition counts past Python's limit, which re refuses with OverflowError.
    "^a{4294967295}$", "^a{4294967296}$", "^a{1,99999999999999999999}$",
])
def test_patterns_that_engines_read_differently_are_refused(pattern: str) -> None:
    assert EXPORT.pattern_problem(pattern), pattern
    assert EXPORT.pattern_longest_match(pattern) is None, pattern


@pytest.mark.parametrize("pattern", [
    "^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$", "^1\\.(0|[1-9][0-9]{0,3})-pre$", "^(?:a|b)$", "^[a$^.-]+$", "^a{1,3}?$",
    "^\\{[a-z{}]{2}\\}$", "^a{2}$", "^a{2,}$", "^a{2,2}$", "^a+?$", "^(?:ab)*?b$", "^[*+?]{2}$", "^a\\*+$",
    "^[\\]a]$", "^[^\\]a]$", "^[a]\\]$",
])
def test_portable_patterns_are_allowed(pattern: str) -> None:
    assert EXPORT.pattern_problem(pattern) is None


def test_every_schema_pattern_refuses_a_trailing_newline_in_models_and_schemas() -> None:
    frame = signed_example()
    frame["body"]["task_id"] += "\n"
    assert not validator(body_schema_file("task.stop")).is_valid(frame["body"])
    with pytest.raises(ValidationError):
        kinds.KINDS["task.stop"].body_model.validate_python(frame["body"])


def test_two_kinds_with_one_generated_name_are_refused() -> None:
    registry = EXPORT.load_yaml("registry.yaml")
    for kind in ("audit.log_entry", "audit_log.entry"):
        registry["kinds"][kind] = dict(registry["kinds"]["skills.changed"], address=f"evt.{kind.replace('.', '_')}")
    with pytest.raises(EXPORT.ContractError, match="same model names"):
        EXPORT.check_registry(registry, TRANSPORT, EXPORT.load_yaml("team-topologies.yaml"), loaded_schemas())


def test_two_schemas_with_one_generated_name_are_refused() -> None:
    schemas = {"a.schema.json": {"$defs": {"note_text": {"type": "string", "maxLength": 1}}},
               "b.schema.json": {"$defs": {"note-text": {"type": "string", "maxLength": 9}}}}
    writer = EXPORT.ModelWriter(schemas)
    writer.named("a.schema.json", "/$defs/note_text")
    with pytest.raises(EXPORT.ContractError, match="already uses"):
        writer.named("b.schema.json", "/$defs/note-text")


@pytest.mark.parametrize(("name", "problem"), [
    ("agent~{team}_{agent}", "separate the ids"),
    ("agent_{team}~{agent}", "fixed word"),
    ("agent{team}~{agent}", "fixed word"),
    ("agent~{team}", "holds each of its filter's ids that its stream's name does not"),
    ("agent~{agent}~{agent}", "once, and no other"),
    ("agent~{agent}~{pool}", "once, and no other"),
    ("agent.{team}~{agent}", "consumer names cannot hold"),
])
def test_consumer_names_that_different_ids_could_share_are_refused(name: str, problem: str) -> None:
    transport = copy.deepcopy(TRANSPORT)
    transport["consumers"]["agent_inbox"]["name"] = name
    with pytest.raises(EXPORT.ContractError, match=problem):
        EXPORT.check_consumer_names(transport)


def test_consumer_name_prefixes_cannot_begin_each_other() -> None:
    transport = copy.deepcopy(TRANSPORT)
    transport["consumers"]["pool"]["name"] = "agent~x~{team}~{pool}"
    with pytest.raises(EXPORT.ContractError, match="begins another prefix"):
        EXPORT.check_consumer_names(transport)


def test_check_mode_compares_bytes_so_rewritten_line_endings_are_stale(tmp_path: Path) -> None:
    generated = tmp_path / "generated"
    generated.mkdir()
    (generated / "a.json").write_bytes(b"{}\r\n")
    (generated / "stray.json").write_bytes(b"{}\n")
    problems = EXPORT.stale({generated / "a.json": "{}\n"}, generated)
    assert problems == [str(generated / "a.json"), f"{generated / 'stray.json'} (not generated)"]


def test_change_refusals_are_the_stores_refusal_codes() -> None:
    assert kinds.CHANGE_REFUSALS == tuple(refusal.value for refusal in ChangeRefusal)


TRANSPORT = json.loads((CONTRACT / "generated" / "transport.json").read_text(encoding="utf-8"))
CONTRACT_SCHEMAS = loaded_schemas()


def test_covered_record_kinds_are_the_stores_record_kinds() -> None:
    assert kinds.COVERED_RECORD_KINDS == tuple(REGISTRY["covered_record_kinds"])
    assert kinds.COVERED_RECORD_KINDS == tuple(record_kind.value for record_kind in ChangeRecordKind)


def test_outcomes_that_ask_for_a_retry_are_not_stored() -> None:
    """README, "Stored outcomes": a retry with the same key is decided again after these outcomes.

    Steering sent while its request waits gets not_started and is sent again under the same
    steering id (0.9.8's held guidance); a staged change waits for the person's decision.
    """

    assert kinds.RETRY_OUTCOMES == frozenset(REGISTRY["retry_outcomes"])
    assert "not_started" in kinds.KINDS["tasks.steer"].reply_errors and "not_started" in kinds.RETRY_OUTCOMES
    assert "waiting" in kinds.KINDS["staged_changes.apply"].reply_errors and "waiting" in kinds.RETRY_OUTCOMES
    assert "retry_later" in kinds.KINDS["team.delete_person_data"].reply_errors and "retry_later" in kinds.RETRY_OUTCOMES
    registry = copy.deepcopy(EXPORT.load_yaml("registry.yaml"))
    registry["retry_outcomes"].append("waiting")
    with pytest.raises(EXPORT.ContractError, match="retry_outcomes lists distinct snake_case names"):
        EXPORT.check_registry(registry, TRANSPORT, EXPORT.load_yaml("team-topologies.yaml"), CONTRACT_SCHEMAS)


@pytest.mark.parametrize(
    ("change", "problem"),
    [
        (lambda t: t["streams"]["UA1_EDGE_WORK_{team}"].update(max_age_seconds=t["classes"]["durable"]["max_expiry_seconds"] - 1),
         "must keep messages"),
        (lambda t: t["streams"]["UA1_EDGE_WORK_{team}"].pop("max_age_seconds"), "must keep messages"),
        (lambda t: t["streams"]["UA1_PART_{team}~{partition}"].pop("max_age_seconds"), "must keep messages"),
        (lambda t: t["classes"]["durable"].update(streams=["UA1_MISSING"]), "unknown stream"),
        (lambda t: t.update(replay_ledger_retention_seconds=t["classes"]["durable"]["max_expiry_seconds"] - 1),
         "replay records"),
    ],
)
def test_transport_settings_that_would_lose_or_replay_messages_are_refused(change, problem) -> None:
    transport = copy.deepcopy(TRANSPORT)
    change(transport)
    with pytest.raises(EXPORT.ContractError, match=problem):
        EXPORT.check_transport(transport)


@pytest.mark.parametrize(
    ("change", "problem"),
    [
        # NATS refuses a stream whose subjects overlap another's.
        (lambda t: t["streams"]["UA1_EDGE_WORK_{team}"].update(subjects=["ua.v1.{team}.*.work.>"]), "overlap"),
        # Agent work left out of every stream would never be stored.
        (lambda t: t["streams"]["UA1_PART_{team}~{partition}"].update(subjects=["ua.v1.{team}.*.work.control.*.{partition}"]),
         "work.agent.{agent} is stored in exactly one"),
        # The account stores an agent's queues under the partition token; a stream without it stores nothing mapped.
        (lambda t: t["streams"]["UA1_PART_{team}~{partition}"].update(
            subjects=["ua.v1.{team}.*.work.agent.*", "ua.v1.{team}.*.work.control.*"]), "end with {partition} exactly"),
        (lambda t: t["streams"]["UA1_POOL_WORK_{team}"].update(subjects=["ua.v1.{team}.*.work.pool.*.{partition}"]),
         "end with {partition} exactly"),
        (lambda t: t["streams"].update({"UA1_PART_{partition}_{team}": t["streams"]["UA1_PART_{team}~{partition}"]}),
         "{partition} as {team}~{partition}"),
        # Requests are answered at once; a stream holding them would keep every request.
        (lambda t: t["streams"]["UA1_EDGE_WORK_{team}"]["subjects"].append("ua.v1.{team}.*.svc.team"), "stores request_reply traffic"),
        # A team's stream holds only that team's work.
        (lambda t: t["streams"]["UA1_POOL_WORK_{team}"]["subjects"].append("ua.v1.*.*.work.edge.extra"),
         "starts ua.v1.{team}."),
        (lambda t: t["streams"].update({"UA1_{team}_{edge}": {"subjects": ["ua.v1.{team}.*.spare"]}}), "may name only"),
        (lambda t: t["consumers"]["edge"].update(stream="UA1_POOL_WORK_{team}"), "stores its filter's subjects"),
        (lambda t: t["consumers"]["agent_inbox"].update(filter="ua.v1.{team}.*.work.agent.{agent}"), "stores its filter's subjects"),
        # An agent's control queue is read on its own, with its own consumer.
        (lambda t: t["streams"]["UA1_PART_{team}~{partition}"]["subjects"].remove("ua.v1.{team}.*.work.control.*.{partition}"),
         "work.control.{agent} is stored in exactly one"),
        (lambda t: t.pop("agent_queues"), "agent_queues names the inbox and the control queue"),
        (lambda t: t["agent_queues"].update(control="work.agent.{agent}"), "agent_queues names the inbox and the control queue"),
        (lambda t: t["consumers"].pop("agent_control"), "has exactly one consumer"),
        (lambda t: t["consumers"]["agent_control"].update(filter=t["consumers"]["agent_inbox"]["filter"]),
         "has exactly one consumer, so the host reads it on its own"),
    ],
)
def test_streams_store_each_queued_address_once_and_nothing_else(change, problem) -> None:
    transport = copy.deepcopy(TRANSPORT)
    change(transport)
    with pytest.raises(EXPORT.ContractError, match=re.escape(problem)):
        EXPORT.check_transport(transport)


def test_every_queued_stream_has_a_byte_limit_from_the_settings_and_refuses_new_messages_when_full() -> None:
    """README, "Stream sizes": nothing queued or set aside is dropped to make room."""

    queues = TRANSPORT["queues"]
    assert (queues["max_bytes_setting"], queues["warn_at_percent_setting"], queues["warn_at_percent_default"]) == (
        "transport.queues.max_bytes", "transport.queues.warn_at_percent", 80)
    queued = {stream for spec in TRANSPORT["classes"].values() for stream in spec.get("streams", [])}
    assert queued == {"UA1_PART_{team}~{partition}", "UA1_POOL_WORK_{team}", "UA1_EDGE_WORK_{team}", "UA1_TEAM_WORK_{team}",
                      "UA1_DLQ_{team}"}
    assert {name: (TRANSPORT["streams"][name]["size_kind"], TRANSPORT["streams"][name]["discard"]) for name in queued} == {
        "UA1_PART_{team}~{partition}": ("partition", "new"), "UA1_POOL_WORK_{team}": ("pool", "new"),
        "UA1_EDGE_WORK_{team}": ("edge", "new"), "UA1_TEAM_WORK_{team}": ("team_services", "new"),
        "UA1_DLQ_{team}": ("dead_letter", "new")}
    assert TRANSPORT["object_store"]["UA1_BLOBS"]["size_kind"] == "blobs"
    assert TRANSPORT["object_store_stream"]["discard"] == "new"
    assert TRANSPORT["object_store_stream"]["max_consumers"] >= 1
    readme = (CONTRACT / "README.md").read_text(encoding="utf-8")
    for text in ("**Stream sizes.**", "`transport.queues.max_bytes`", "`transport.queues.warn_at_percent`",
                 "(80 by default)", "**When the stream is full.**"):
        assert text in readme


@pytest.mark.parametrize(
    ("change", "problem"),
    [
        # Dropping the oldest messages would lose unread set-aside copies and notices.
        (lambda t: t["streams"]["UA1_DLQ_{team}"].update(discard="old"), "UA1_DLQ_{team} refuses new messages"),
        (lambda t: t["streams"]["UA1_TEAM_WORK_{team}"].pop("discard"), "UA1_TEAM_WORK_{team} refuses new messages"),
        (lambda t: t["streams"]["UA1_PART_{team}~{partition}"].pop("size_kind"), "names its byte limit's size kind"),
        (lambda t: t["streams"]["UA1_EDGE_WORK_{team}"].update(size_kind="agent_work"), "names its byte limit's size kind"),
        (lambda t: t["object_store"]["UA1_BLOBS"].pop("size_kind"), "object_store.UA1_BLOBS names its byte limit's size kind"),
        (lambda t: t["object_store"]["UA1_BLOBS"].update(size_kind="agent_work"), "object_store.UA1_BLOBS names its byte limit's size kind"),
        (lambda t: t["queues"]["size_kinds"].append("agent_work"), "unused ['agent_work']"),
        (lambda t: t["queues"]["size_kinds"].append("edge"), "distinct snake_case"),
        (lambda t: t["queues"].update(max_bytes_setting="queues.max_bytes"), "names the settings"),
        (lambda t: t["queues"].pop("warn_at_percent_setting"), "names the settings"),
        (lambda t: t["queues"].update(warn_at_percent_default=100), "from 1 to 99"),
        (lambda t: t.pop("queues"), "names the settings"),
        (lambda t: t["queues"].pop("max_messages_per_subject_setting"), "names the settings"),
    ],
)
def test_stream_sizes_that_would_drop_messages_or_name_no_setting_are_refused(change, problem) -> None:
    transport = copy.deepcopy(TRANSPORT)
    change(transport)
    with pytest.raises(EXPORT.ContractError, match=re.escape(problem)):
        EXPORT.check_transport(transport)


def test_the_partition_streams_cap_each_senders_waiting_messages_per_agent_from_the_settings() -> None:
    """Review point FA-3 of PR #151: one agent's backlog must leave room for its partition's control messages."""

    setting = "transport.queues.max_messages_per_subject"
    assert TRANSPORT["queues"]["max_messages_per_subject_setting"] == setting
    capped = {name: (stream.get("max_msgs_per_subject_setting"), stream.get("max_msgs_per_subject"),
                     stream.get("discard_new_per_subject", False)) for name, stream in TRANSPORT["streams"].items()}
    assert capped == {
        "UA1_PART_{team}~{partition}": (setting, None, True),
        "UA1_POOL_WORK_{team}": (None, None, False), "UA1_EDGE_WORK_{team}": (None, None, False),
        "UA1_TEAM_WORK_{team}": (None, None, False),
        "UA1_DLQ_{team}": (None, 1, False),  # a retried set-aside replaces its copy
    }


PART = "UA1_PART_{team}~{partition}"


@pytest.mark.parametrize(
    ("change", "problem"),
    [
        (lambda t: t["streams"][PART].pop("max_msgs_per_subject_setting"), f"stream {PART} stores agents' queues"),
        (lambda t: t["streams"][PART].update(max_msgs_per_subject_setting="transport.queues.cap"),
         f"stream {PART} stores agents' queues"),
        (lambda t: t["streams"][PART].update(max_msgs_per_subject=16), "from transport.queues.max_messages_per_subject alone"),
        # At the cap NATS would drop the agent's oldest queued message instead of refusing the sender.
        (lambda t: t["streams"][PART].pop("discard_new_per_subject"), "discard_new_per_subject: true"),
        (lambda t: t["streams"][PART].update(discard_new_per_subject="yes"), "discard_new_per_subject: true"),
        (lambda t: t["streams"]["UA1_POOL_WORK_{team}"].update(discard_new_per_subject=True),
         "UA1_POOL_WORK_{team} sets discard_new_per_subject only with its cap from"),
        # With its fixed cap of 1 a retried set-aside would be refused instead of replacing its copy.
        (lambda t: t["streams"]["UA1_DLQ_{team}"].update(discard_new_per_subject=True),
         "UA1_DLQ_{team} sets discard_new_per_subject only with its cap from"),
        (lambda t: t["streams"]["UA1_POOL_WORK_{team}"].update(
            max_msgs_per_subject_setting="transport.queues.cap", discard_new_per_subject=True),
         "UA1_POOL_WORK_{team} takes its per-subject cap from transport.queues.max_messages_per_subject alone"),
    ],
)
def test_a_per_subject_cap_that_misses_agents_queues_or_drops_their_messages_is_refused(change, problem) -> None:
    transport = copy.deepcopy(TRANSPORT)
    change(transport)
    with pytest.raises(EXPORT.ContractError, match=re.escape(problem)):
        EXPORT.check_transport(transport)


def test_the_account_maps_every_agent_address_to_its_partition_and_nothing_else() -> None:
    """README, "Partitions": the inbox, the control queue and live control get the partition token."""

    partitions = TRANSPORT["partitions"]
    assert (partitions["count_setting"], partitions["default_count"]) == ("transport.queues.partitions", 96)
    assert partitions["max_count"] == kinds.MAX_PARTITION_COUNT
    assert EXPORT.partitioned_addresses(TRANSPORT) == ["work.agent.{agent}", "work.control.{agent}", "ctl.agent.{agent}"]
    assert partitions["account_mappings"]["ua.v1.*.*.work.agent.*"] == (
        "ua.v1.{{wildcard(1)}}.{{wildcard(2)}}.work.agent.{{wildcard(3)}}.{{partition(COUNT,1,3)}}")
    # The signed subject stays unmapped; NATS stores, delivers and checks grants on the mapped one.
    assert EXPORT.stored_subject("work.agent.{agent}", "*", TRANSPORT) == "ua.v1.{team}.*.work.agent.{agent}.{partition}"
    assert EXPORT.stored_subject("work.pool.{pool}", "*", TRANSPORT) == "ua.v1.{team}.*.work.pool.{pool}"
    assert EXPORT.publish_subject("work.control.{agent}", TRANSPORT) == "ua.v1.{team}.{self}.work.control.*.*"
    assert EXPORT.subscribe_subject("ctl.agent.{agent}", TRANSPORT) == "ua.v1.{team}.*.ctl.agent.*.{partition}"
    # The mapping check probes every mapped address under its own scope, where no stream stores anything.
    assert EXPORT.probe_grant(TRANSPORT) == "ua.v1._probe.{self}.>"
    assert kinds.PARTITION_ACCOUNT_MAPPINGS == partitions["account_mappings"]


@pytest.mark.parametrize(
    ("change", "problem"),
    [
        (lambda t: t.pop("partitions"), "names the setting transport.queues.partitions"),
        (lambda t: t["partitions"].update(count_setting="transport.partitions"), "names the setting"),
        (lambda t: t["partitions"].update(max_count=100), "positive multiple of 32"),
        (lambda t: t["partitions"].update(max_count=0), "positive multiple of 32"),
        (lambda t: t["partitions"].update(default_count=0), "from 1 to max_count"),
        (lambda t: t["partitions"].update(default_count=t["partitions"]["max_count"] + 1), "from 1 to max_count"),
        (lambda t: t["partitions"].update(default_count=96.0), "from 1 to max_count"),
        # Live control left unmapped would reach no host: hosts subscribe per partition.
        (lambda t: t["partitions"]["account_mappings"].pop("ua.v1.*.*.ctl.agent.*"), "account_mappings map exactly"),
        # Hashing the sender slot would spread one agent's queues over partitions.
        (lambda t: t["partitions"]["account_mappings"].update({"ua.v1.*.*.work.agent.*": (
            "ua.v1.{{wildcard(1)}}.{{wildcard(2)}}.work.agent.{{wildcard(3)}}.{{partition(COUNT,2,3)}}")}),
         "account_mappings map exactly"),
        (lambda t: t["partitions"]["account_mappings"].update({"ua.v1.*.*.work.pool.*": "ua.v1.x"}),
         "account_mappings map exactly"),
        (lambda t: t["partitions"].pop("probe_scope"), "the account mappings and the probe scope"),
        # A probe scope a team id could take would reach that team's receivers and streams.
        (lambda t: t["partitions"].update(probe_scope="team_probe"), "probe_scope is a token starting with _"),
        (lambda t: t["partitions"].update(probe_scope="_install"), "other than installation_scope"),
        (lambda t: t["partitions"].update(probe_scope="_pro.be"), "probe_scope is a token starting with _"),
    ],
)
def test_partition_settings_and_mappings_the_contract_cannot_keep_are_refused(change, problem) -> None:
    transport = copy.deepcopy(TRANSPORT)
    change(transport)
    with pytest.raises(EXPORT.ContractError, match=re.escape(problem)):
        EXPORT.check_transport(transport)


def test_streams_store_a_full_size_frame_with_the_largest_headers_senders_may_set() -> None:
    """README, "NATS headers": JetStream counts headers in a stream's maximum message size."""

    assert EXPORT.largest_header_block(CONTRACT_SCHEMAS) == 891 <= TRANSPORT["limits"]["max_header_bytes"] == 1024
    readme = (CONTRACT / "README.md").read_text(encoding="utf-8")
    assert "is 891 bytes" in readme and "is 1,024" in readme
    for change, problem in (
            (lambda t: t["limits"].update(max_header_bytes=890), "max_header_bytes holds the largest header block"),
            (lambda t: t["streams"]["UA1_EDGE_WORK_{team}"].update(max_message_bytes=262144), "UA1_EDGE_WORK_{team}'s max_message_bytes"),
            (lambda t: t["limits"].update(nats_max_payload_bytes=262144), "fit nats_max_payload_bytes")):
        transport = copy.deepcopy(TRANSPORT)
        change(transport)
        with pytest.raises(EXPORT.ContractError, match=problem):
            EXPORT.check_message_sizes(transport, CONTRACT_SCHEMAS)


def test_a_team_wide_address_is_received_by_the_same_roles_for_every_kind() -> None:
    """The scheduler answers only run_context.sign, so it listens at svc.scheduler, not svc.team."""

    registry = copy.deepcopy(EXPORT.load_yaml("registry.yaml"))
    registry["kinds"]["run_context.sign"]["address"] = "svc.team"
    with pytest.raises(EXPORT.ContractError, match="every kind sent there has those receivers"):
        EXPORT.check_registry(registry, TRANSPORT, EXPORT.load_yaml("team-topologies.yaml"), CONTRACT_SCHEMAS)


def test_a_kind_cannot_outlive_its_delivery_class() -> None:
    registry = EXPORT.load_yaml("registry.yaml")
    registry["kinds"]["agent.pause"]["expiry_seconds"] = TRANSPORT["classes"]["request_reply"]["max_expiry_seconds"] + 1
    with pytest.raises(EXPORT.ContractError, match="max_expiry_seconds"):
        EXPORT.check_registry(registry, TRANSPORT, EXPORT.load_yaml("team-topologies.yaml"), loaded_schemas())


def test_every_kind_has_a_model_and_every_model_a_kind() -> None:
    assert set(kinds.KINDS) == set(REGISTRY["kinds"])
    adapters = {name.removesuffix("BodyAdapter") for name in dir(models) if name.endswith("BodyAdapter")}
    assert adapters == {EXPORT.class_name(kind) for kind in REGISTRY["kinds"]}
    for name, spec in kinds.KINDS.items():
        entry = REGISTRY["kinds"][name]
        assert (spec.reply_model is not None) == ("reply" in entry)
        assert spec.reply_errors == tuple(entry.get("reply", {}).get("errors", ()))
        addresses = {EXPORT.audience_target(address): address for address in EXPORT.entry_addresses(entry)}
        assert (spec.delivery_class, spec.addresses, spec.expiry_seconds) == (entry["class"], addresses, entry["expiry_seconds"])
        copies = tuple(EXPORT.audience_target(address) for address in entry.get("copy_to", []))
        assert (spec.copies, spec.idempotency) == (copies, tuple(entry["idempotency"]))
        assert spec.topology_edges == tuple(EXPORT.topology_edges(entry))
        assert spec.authority_binding == EXPORT.binding_spec(entry)
        for address in EXPORT.own_addresses(entry):
            assert spec.senders_by_target.get(EXPORT.audience_target(address), spec.senders) == tuple(EXPORT.address_senders(entry, address))
    assert kinds.VERIFICATION_REFUSALS == tuple(item["code"] for item in REGISTRY["verification_refusals"])


def consumer_grants() -> set[str]:
    """Every JetStream subject a reader may be granted: each consumer by its exact name, ids still placeholders.

    In a partition stream, any consumer: they all belong to agents of the partition's owner.
    """

    grants = set()
    for consumer in TRANSPORT["consumers"].values():
        stream = consumer["stream"]
        name = "*" if "{partition}" in stream else consumer["name"]
        grants |= {f"$JS.API.CONSUMER.INFO.{stream}.{name}", f"$JS.API.CONSUMER.MSG.NEXT.{stream}.{name}",
                   f"$JS.ACK.{stream}.{name}.>"}
    return grants


def test_permissions_name_exact_receivers_and_publish_only_under_the_senders_own_id() -> None:
    """A host reads only the queues and control requests of the ids membership code fills in (README, "Grants ...")."""

    folder = CONTRACT / "generated" / "permissions"
    assert "team_grants" not in TRANSPORT
    management = EXPORT.stream_management_grants(TRANSPORT)
    buckets = EXPORT.key_value_grants(TRANSPORT)
    blobs = EXPORT.object_store_grants(TRANSPORT)
    for role in REGISTRY["host_roles"]:
        document = json.loads((folder / f"{role}.json").read_text(encoding="utf-8"))
        grants = consumer_grants() | management.get(role, set()) | buckets.get(role, set()) | blobs.get(role, set())
        # The topology owner's mapping check probes its own addresses under the probe scope (README, "Partitions").
        probe = f"ua.v1.{kinds.PARTITION_PROBE_SCOPE}.{{self}}.>"
        probing = role == TRANSPORT["topology_owner"]
        assert (probe in document["publish"], probe in document["subscribe"]) == (probing, probing)
        for subject in document["publish"]:
            if subject.startswith(("$JS.", "$KV.", "$O.")):
                assert subject in grants, (role, subject)
            elif subject != probe:
                assert subject.startswith(("ua.v1.{team}.{self}.", "ua.v1._install.{self}.")), (role, subject)
        assert document["subscribe"][0] == "_INBOX.{self}.>"
        for subject in (item for item in document["subscribe"][1:] if item != probe):
            prefix = "ua.v1._install.*." if subject.startswith("ua.v1._install.") else "ua.v1.{team}.*."
            # Only the sender slot is a wildcard, and the agent within a partition the host owns; every
            # other receiver id is a placeholder.
            rest = subject.removeprefix(prefix).removesuffix(".*.{partition}")
            assert subject.startswith(prefix) and "*" not in rest and "{agent}" not in subject, subject
        receives_requests = False
        for entry in REGISTRY["kinds"].values():
            for address in EXPORT.entry_addresses(entry):
                if role in EXPORT.address_senders(entry, address):
                    assert EXPORT.publish_subject(address, TRANSPORT) in document["publish"]
                receives = role in EXPORT.receiving_roles(entry, address, TRANSPORT)
                if entry["class"] not in {"durable", "dead_letter"}:
                    granted = EXPORT.subscribe_subject(address, TRANSPORT)
                    assert (granted in document["subscribe"]) == receives, (role, address)
                receives_requests |= receives and entry["class"] == "request_reply"
        expires = f"{TRANSPORT['classes']['request_reply']['max_expiry_seconds'] + TRANSPORT['clock_skew_seconds']}s"
        assert document.get("allow_responses") == ({"max": 1, "expires": expires} if receives_requests else None)


def expanded(role: str, placement: HostPlacement | None = None, **ids: list[str] | list[int]) -> set[str]:
    """A role's permission subjects filled for one host, as membership code fills them (README, "Filling the templates").

    Without ``placement``, the host serves team_example and owns, runs or serves ``ids``
    (``partition``, ``pool`` and ``edge`` lists) there.
    """

    document = json.loads((CONTRACT / "generated" / "permissions" / f"{role}.json").read_text(encoding="utf-8"))
    if placement is None:
        placement = HostPlacement(f"{role}-1", ("team_example",),
                                  **{f"{name}s": {"team_example": tuple(values)} for name, values in ids.items()},
                                  installation="install_example", peers=("install_peer",))
    filled = host_permissions(document, placement)
    return set(filled["publish"]) | set(filled["subscribe"])


def test_a_released_partition_leaves_the_credential_of_the_host_giving_it_up() -> None:
    """README, "Credentials follow ownership": the renewal that gives a partition up gets a credential without it.

    The authority fills ``{partition}`` from ownership records. A ``released`` record still
    names the old host, so only the record's state keeps the partition out of that host's
    next credential before the new owner's record is written.
    """

    released = json.loads((CONTRACT / "examples/state/valid/partition_owner/worker-host-released-8.json").read_text())
    records = [models.PartitionOwnerStateAdapter.validate_python(body) for body in (
        released["body"],
        {**released["body"], "partition": 3, "state": "owned", "reason": "initial"},
        {**released["body"], "team": "team_other", "partition": 8, "state": "owned", "reason": "initial"},
        {**released["body"], "partition": 9, "state": "owned", "host": "worker-host-2", "reason": "initial"},
    )]
    assert released["body"]["state"] == "released" and released["body"]["partition"] == 8
    owned = owned_partitions(records, "worker-host-1")
    assert owned == {"team_example": (3,), "team_other": (8,)}
    placement = HostPlacement("worker-host-1", ("team_example", "team_other"), partitions=owned,
                              installation="install_example")
    subjects = expanded("worker_host", placement)
    assert "$JS.API.CONSUMER.MSG.NEXT.UA1_PART_team_example~3.*" in subjects
    assert "$JS.API.CONSUMER.MSG.NEXT.UA1_PART_team_other~8.*" in subjects
    assert not {subject for subject in subjects if "team_example~8" in subject or subject.endswith("team_example.*.ctl.agent.*.8")
                or ".team_example.8." in subject or "~9" in subject}


def test_a_host_holds_no_grant_on_another_hosts_partitions() -> None:
    """The worker host owning partition 3 cannot read partition 5's queues or hear its agents' control requests."""

    worker = expanded("worker_host", partition=[3], pool=["researcher"])
    own, other = "UA1_PART_team_example~3", "UA1_PART_team_example~5"
    assert {f"$JS.API.CONSUMER.MSG.NEXT.{own}.*", f"$JS.API.CONSUMER.INFO.{own}.*", f"$JS.ACK.{own}.*.>",
            "ua.v1.team_example.*.ctl.agent.*.3", "$KV.UA1_AGENTS.team_example.3.*"} <= worker
    assert not {subject for subject in worker if other in subject or subject.endswith(".5") or ".5." in subject}
    # Bucket watches, blob reads and the partition streams' consumers are read by any name; no pool
    # consumer is a wildcard for a worker host, which runs no pool controller.
    assert not {subject for subject in worker if subject.endswith(".*") and "CONSUMER" in subject
                and ".KV_" not in subject and ".OBJ_" not in subject and ".UA1_PART_" not in subject}
    # Gaining a partition is a new credential, with that partition's subjects added; gaining an agent
    # in a partition it owns changes nothing.
    moved = expanded("worker_host", partition=[3, 5], pool=["researcher"])
    assert f"$JS.API.CONSUMER.MSG.NEXT.{other}.*" in moved - worker


def test_a_host_serving_two_teams_gets_grants_only_on_each_partitions_own_team() -> None:
    """Team A's partition 7 and team B's partition 7 are different queues; a host owning one never reaches the other."""

    placement = HostPlacement("worker-host-1", ("team_a", "team_b"),
                              partitions={"team_a": (7,)}, pools={"team_b": ("writer",)})
    subjects = expanded("worker_host", placement)
    assert "$JS.API.CONSUMER.MSG.NEXT.UA1_PART_team_a~7.*" in subjects
    assert "ua.v1.team_a.*.ctl.agent.*.7" in subjects
    assert not {subject for subject in subjects if "team_b" in subject and ("~7" in subject or subject.endswith(".7"))}
    assert not {subject for subject in subjects if "writer" in subject and "team_a" in subject}
    # A subject that names no agent, pool or edge serves every team of the host.
    assert {subject for subject in subjects if subject.startswith("ua.v1.team_b.worker-host-1.")}


@pytest.mark.parametrize("role", sorted(path.stem for path in (CONTRACT / "generated" / "permissions").glob("*.json")))
def test_every_roles_templates_fill_to_exact_ids(role: str) -> None:
    placement = HostPlacement(f"{role}-1", ("team_a", "team_b"), partitions={"team_a": (0, 95), "team_b": (0,)},
                              pools={"team_a": ("researcher",)}, edges={"team_b": ("web",)},
                              installation="install_example", peers=("install_peer", "install_other"))
    subjects = expanded(role, placement)
    assert subjects and not {subject for subject in subjects if "{" in subject}


def test_a_credential_fits_the_limit_servers_read_and_the_jwt_field_allows() -> None:
    """README, "Credential size": max_credential_bytes and the jwt field's maxLength are one limit."""

    schemas = loaded_schemas()
    jwt = schemas["common.schema.json"]["$defs"]["connection_credential"]["properties"]["jwt"]
    assert jwt["maxLength"] == TRANSPORT["limits"]["max_credential_bytes"] == 65536
    transport = copy.deepcopy(TRANSPORT)
    transport["limits"]["max_credential_bytes"] = 16384
    with pytest.raises(EXPORT.ContractError, match="max_credential_bytes"):
        EXPORT.check_message_sizes(transport, schemas)


def test_a_placement_names_only_teams_its_host_serves() -> None:
    with pytest.raises(ValueError, match="teams the host does not serve"):
        HostPlacement("worker-host-1", ("team_a",), partitions={"team_b": (1,)})
    for numbers in ((-1,), (kinds.MAX_PARTITION_COUNT,), (3, 3), (True,), ("3",)):
        with pytest.raises(ValueError, match="distinct numbers from 0"):
            HostPlacement("worker-host-1", ("team_a",), partitions={"team_a": numbers})
    # No template names an agent any more: a host's grants follow its partitions.
    with pytest.raises(ValueError, match="cannot fill"):
        host_subjects("ua.v1.{team}.*.ctl.agent.{agent}", HostPlacement("worker-host-1", ("team_a",)))
    with pytest.raises(ValueError, match="cannot fill"):
        host_subjects("ua.v1.{team}.{person}.x", HostPlacement("worker-host-1", ("team_a",)))
    # {installation} needs the host's installation; a peer is never the host's own installation.
    with pytest.raises(ValueError, match="names no installation"):
        host_subjects("$KV.UA1_CERTS.revocations.{installation}", HostPlacement("worker-host-1", ("team_a",)))
    with pytest.raises(ValueError, match="is not a peer"):
        HostPlacement("edge-adapter-1", ("team_a",), installation="install_example", peers=("install_example",))
    with pytest.raises(ValueError, match="cannot fill"):
        host_subjects("$KV.X.{peer}.{team}", HostPlacement("edge-adapter-1", ("team_a",), peers=("install_peer",)))


# Each permission placeholder, filled with the longest id its definition allows; a partition is
# filled with the most digits a number below the count can have (permission_bytes).
PLACEHOLDER_IDS = {"team": "team_id", "pool": "agent_type", "edge": "token_id", "self": "runtime_id",
                   "installation": "installation_id", "peer": "installation_id"}
# The JWT's header, claims and signature beside its permissions (README, "Credential size").
JWT_ROOM = 1024


def permission_bytes(subjects: list[str], partitions: int = kinds.MAX_PARTITION_COUNT) -> int:
    """Bytes of permission JSON for these templates, each placeholder filled with its longest id."""

    def longest(match: re.Match[str]) -> str:
        if match.group(1) == "partition":
            return "9" * len(str(partitions - 1))
        return "a" * longest_id(PLACEHOLDER_IDS[match.group(1)])

    return sum(len(re.sub(r"\{([a-z_]+)\}", longest, subject)) + len('"",') for subject in subjects)


def role_templates(role: str) -> list[str]:
    document = json.loads((CONTRACT / "generated" / "permissions" / f"{role}.json").read_text(encoding="utf-8"))
    return document["publish"] + document["subscribe"]


def credential_growth(role: str, placeholder: str, partitions: int = kinds.MAX_PARTITION_COUNT) -> int:
    """Bytes of permission JSON one more ``placeholder`` id adds to ``role``'s credential, every id as long as allowed."""

    return permission_bytes([template for template in role_templates(role) if "{" + placeholder + "}" in template],
                            partitions)


def credential_json(role: str, partitions: int, pools: int) -> int:
    """Permission JSON of a host of ``role`` that serves one team, owns ``partitions`` of it and runs ``pools``."""

    fixed = permission_bytes([template for template in role_templates(role)
                              if not re.search(r"\{(partition|pool|edge)\}", template)], partitions)
    return (fixed + partitions * credential_growth(role, "partition", partitions)
            + pools * credential_growth(role, "pool", partitions))


def fits(json_bytes: int) -> bool:
    """Whether a NATS user JWT with this much permission JSON fits max_credential_bytes (base64url: 3 bytes become 4)."""

    return json_bytes <= TRANSPORT["limits"]["max_credential_bytes"] * 3 // 4 - JWT_ROOM


def test_the_readme_states_what_each_owned_partition_and_pool_adds_to_a_credential() -> None:
    readme = " ".join((CONTRACT / "README.md").read_text(encoding="utf-8").split())
    assert (longest_id("team_id"), longest_id("agent_id"), longest_id("agent_type")) == (24, 32, 25)
    default = TRANSPORT["partitions"]["default_count"]
    partition = max(credential_growth(role, "partition", default) for role in ("lead_host", "worker_host"))
    pool = max(credential_growth(role, "pool", default) for role in ("lead_host", "worker_host"))
    assert f"{partition} bytes of permission JSON" in readme and f"{pool} bytes with" in readme
    assert f"about {-(-partition * 4 // 3):,} bytes" in readme
    # A host's credential names no agent, so the agent id cap no longer bounds how many agents it runs.
    assert credential_growth("lead_host", "agent") == credential_growth("worker_host", "agent") == 0


def test_the_partition_cap_is_the_largest_count_every_credential_still_fits() -> None:
    """README, "Credential size" (C02): max_count is derived, not chosen.

    At the cap, a host that owns every partition of its team beside 10 worker pools and the
    team services, which withdraw from every partition stream, both fit max_credential_bytes
    with the longest ids; one step more and at least one does not. The default, 96, fits.
    """

    cap, step = kinds.MAX_PARTITION_COUNT, EXPORT.PARTITION_COUNT_STEP

    def every_credential_fits(count: int) -> bool:
        return all(fits(credential_json(role, count, 10)) for role in ("lead_host", "worker_host")) \
            and fits(credential_json("team_services", count, 0))

    assert every_credential_fits(cap) and not every_credential_fits(cap + step)
    default = TRANSPORT["partitions"]["default_count"]
    host = max(credential_json(role, default, 10) for role in ("lead_host", "worker_host"))
    assert fits(host)
    readme = " ".join((CONTRACT / "README.md").read_text(encoding="utf-8").split())
    assert f"about {round((host * 4 // 3 + JWT_ROOM) / 1000)} KB" in readme
    assert f"at most {cap} partitions" in readme


def test_a_runtime_that_owns_or_withdraws_partitions_serves_one_team() -> None:
    """README, "Credential size" (owner decision of 2026-11-17): the bound counts one team per such runtime.

    Every role whose grants name partitions is a single-team role, so its credential holds one
    team's partitions and pools; the team services' credential for their team at the default
    count is the stated size. The multi-team figures this replaced are gone.
    """

    default = TRANSPORT["partitions"]["default_count"]
    readme = " ".join((CONTRACT / "README.md").read_text(encoding="utf-8").split())
    assert TRANSPORT["single_team_roles"] == list(kinds.SINGLE_TEAM_ROLES) == ["lead_host", "worker_host", "team_services",
                                                                               "edge_adapter", "scheduler"]
    partitioned = {role for role in REGISTRY["host_roles"]
                   if any("{partition}" in template for template in role_templates(role))}
    assert partitioned <= set(kinds.SINGLE_TEAM_ROLES)
    services = credential_json("team_services", default, 0)
    assert fits(services) and f"about {round((services * 4 // 3 + JWT_ROOM) / 1000)} KB at {default} partitions" in readme
    for gone in ("partition-team pairs", "each further team", "serves two teams"):
        assert gone not in readme
    for change, problem in ((lambda t: t["single_team_roles"].remove("team_services"), "missing ['team_services']"),
                            (lambda t: t["single_team_roles"].remove("scheduler"), "missing ['scheduler']"),
                            (lambda t: t["single_team_roles"].append("installation_authority"),
                             "installation-wide ['installation_authority']"),
                            (lambda t: t["single_team_roles"].append("gateway"), "installation-wide ['gateway']"),
                            (lambda t: t["single_team_roles"].append("nobody"), "distinct host roles")):
        transport = copy.deepcopy(EXPORT.load_yaml("transport.yaml"))
        change(transport)
        with pytest.raises(EXPORT.ContractError, match=re.escape(problem)):
            EXPORT.check_single_team_roles(REGISTRY, transport)


def gateway_credential_json(teams: int, routes: int) -> int:
    """Permission JSON of a gateway that serves ``teams`` teams with ``routes`` routes (edges) each."""

    templates = role_templates("gateway")
    fixed = permission_bytes([template for template in templates if "{team}" not in template and "{edge}" not in template])
    return fixed + teams * gateway_growth("team") + teams * routes * gateway_growth("edge")


def gateway_growth(placeholder: str) -> int:
    """Bytes of permission JSON one more team (its subjects that name no edge) or one more route adds to a gateway."""

    return permission_bytes([template for template in role_templates("gateway") if "{" + placeholder + "}" in template
                             and (placeholder == "edge" or "{edge}" not in template)])


@pytest.mark.parametrize("routes", [1, 3])
def test_the_installation_wide_gateways_credential_bounds_its_teams(routes: int) -> None:
    """README, "Credential size" (C42): the gateway's credential grows with its teams and their routes."""

    readme = " ".join((CONTRACT / "README.md").read_text(encoding="utf-8").split())
    assert f"{gateway_growth('team'):,} bytes of permission JSON for each team and {gateway_growth('edge')} more" in readme
    most = max(teams for teams in range(1, 65) if fits(gateway_credential_json(teams, routes)))
    assert not fits(gateway_credential_json(most + 1, routes))
    stated = {1: f"At most {most} teams fit with one route each", 3: f"and {most} with three"}[routes]
    assert stated in readme
    # The join schema still allows 64 teams; the credential, not the schema, limits the gateway's.
    assert most < 64 and "gateway" not in kinds.SINGLE_TEAM_ROLES


def test_the_team_services_withdraw_from_every_partition_of_each_team_they_serve() -> None:
    """README, "Filling the templates" (C21): their {partition} is every partition, not ownership records."""

    count = TRANSPORT["partitions"]["default_count"]
    placement = HostPlacement("team-services-1", ("team_a", "team_b"),
                              partitions=every_partition(("team_a", "team_b"), count), installation="install_example")
    publish = set(host_permissions(role_permissions("team_services"), placement)["publish"])
    for team in ("team_a", "team_b"):
        expected = {f"UA1_PART_{team}~{number}" for number in range(count)}
        for prefix in (
            f"$JS.API.STREAM.MSG.GET.UA1_PART_{team}~",
            f"$JS.API.STREAM.MSG.DELETE.UA1_PART_{team}~",
            f"$JS.API.STREAM.INFO.UA1_PART_{team}~",
            f"$JS.API.CONSUMER.LIST.UA1_PART_{team}~",
        ):
            streams = {subject.rsplit(".", 1)[-1] for subject in publish if subject.startswith(prefix)}
            assert streams == expected, (team, prefix)
    assert every_partition(("team_a",), 3) == {"team_a": (0, 1, 2)}
    with pytest.raises(ValueError, match="partition count"):
        every_partition(("team_a",), kinds.MAX_PARTITION_COUNT + 1)


def test_only_the_gateway_lists_the_streams_for_the_size_warning() -> None:
    """README, "Stream sizes" (C22): the gateway's storage warnings read every stream's limit and size."""

    assert TRANSPORT["size_check"] == {"role": "gateway"}
    for role in REGISTRY["host_roles"]:
        publish = set(role_permissions(role)["publish"])
        assert ("$JS.API.STREAM.LIST" in publish) == (role == "gateway"), role
        assert ("$JS.API.INFO" in publish) == (role in {"gateway", "installation_authority"}), role
    for spec in ({"role": "installation_authority"}, {"role": "nobody"}, {"role": "gateway", "every": 60}, None):
        transport = copy.deepcopy(TRANSPORT)
        transport["size_check"] = spec
        with pytest.raises(EXPORT.ContractError, match="size_check"):
            EXPORT.check_size_check(REGISTRY, transport)


@pytest.mark.parametrize(("form", "template", "covered"), [
    ("<team>.<partition>.<agent>", "{team}.{partition}.*", True),
    ("<team>.<agent>", "{team}.{partition}.*", False),
    ("<team>.<partition>.<agent>", "{team}.*", False),
    ("<team>.partition.<partition>", "{team}.partition.*", True),
    ("<team>.partition.<partition>", "{team}.*", False),
    ("host.<installation>.<runtime>.<membership_epoch>", "host.{peer}.>", True),
    ("host.<installation>.<runtime>.<membership_epoch>", "host.{installation}.>", True),
    ("<runtime>", "{self}", True),
    ("<team>", "{self}", False),
    ("<team>.<entry>.<id>", "{team}.>", True),
    ("<team>", "{team}.>", False),
    ("revocations.<installation>", "revocations.{team}", False),
])
def test_a_records_key_form_must_fit_its_writers_key_templates(form: str, template: str, covered: bool) -> None:
    """C23: a record's key and its writers' grants cannot drift apart unnoticed."""

    assert EXPORT.key_form_covered(form, template) is covered


def test_the_generator_refuses_a_record_key_its_writers_cannot_write() -> None:
    registry = copy.deepcopy(REGISTRY)
    registry["state_records"]["agent"]["key"] = "<team>.<agent>"
    with pytest.raises(EXPORT.ContractError, match="fits none of lead_host's key templates"):
        EXPORT.check_key_value(registry, TRANSPORT)
    schemas = copy.deepcopy(loaded_schemas())
    schemas["common.schema.json"]["$defs"]["partition"]["maximum"] = kinds.MAX_PARTITION_COUNT
    with pytest.raises(EXPORT.ContractError, match="partition is a whole number"):
        EXPORT.check_state_records(REGISTRY, TRANSPORT, schemas)


def test_only_the_topology_owner_sets_up_streams_and_only_the_team_services_withdraw_queued_work() -> None:
    """README, "Who sets up the streams" and "Withdrawing queued work"."""

    assert (TRANSPORT["topology_owner"], TRANSPORT["withdrawal"]["role"]) == ("installation_authority", "team_services")
    buckets, blobs = EXPORT.key_value_grants(TRANSPORT), EXPORT.object_store_grants(TRANSPORT)
    for role in REGISTRY["host_roles"]:
        # Bucket and blob reads, watches and blob deletes have their own grants (README, "Key-value grants",
        # "Blobs"); the queues are what count here.
        publish = [subject for subject in role_permissions(role)["publish"]
                   if subject not in buckets.get(role, set()) | blobs.get(role, set())]
        creates = {subject for subject in publish if ".CREATE." in subject or ".UPDATE." in subject or ".DELETE." in subject}
        deletes = {subject for subject in creates if ".MSG.DELETE." in subject}
        reads = {subject for subject in publish if ".MSG.GET." in subject or ".DIRECT.GET." in subject}
        if role == "installation_authority":
            # Every stream of the account: it holds the account's signing key, so a line per team and
            # partition would add no safety and grow with both.
            assert EXPORT.TOPOLOGY_OWNER_GRANTS <= set(publish)
            assert {"$JS.API.INFO", "$JS.API.STREAM.CREATE.*", "$JS.API.STREAM.DELETE.*", "$JS.API.CONSUMER.CREATE.*.*.>",
                    "$JS.API.STREAM.MSG.DELETE.*"} <= set(publish)
            assert not {subject for subject in publish if "{team}" in subject and subject.startswith("$JS.")}
        elif role == "team_services":
            # Their own team's streams only: no grant reaches another team's streams, or their own inbox's stream.
            withdrawal_streams = ("UA1_PART_{team}~{partition}", "UA1_POOL_WORK_{team}", "UA1_EDGE_WORK_{team}")
            streams = (*withdrawal_streams, "UA1_DLQ_{team}")
            assert deletes == creates == {f"$JS.API.STREAM.MSG.DELETE.{stream}" for stream in streams}
            assert reads == {f"$JS.API.STREAM.MSG.GET.{stream}" for stream in streams}
            consumer_lists = {subject for subject in publish if subject.startswith("$JS.API.CONSUMER.LIST.")}
            assert consumer_lists == {f"$JS.API.CONSUMER.LIST.{stream}" for stream in withdrawal_streams}
            stream_infos = {subject for subject in publish if subject.startswith("$JS.API.STREAM.INFO.")}
            # Read-only STREAM.INFO on UA1_TEAM_WORK_{team} lets team_services warn administrators of near-expiry
            # without granting MSG.GET, MSG.DELETE, or CONSUMER.LIST on its own inbox (C26).
            assert stream_infos == {f"$JS.API.STREAM.INFO.{stream}" for stream in (*streams, "UA1_TEAM_WORK_{team}")}
        else:
            assert not creates and not reads, role
    for change, problem in ((lambda t: t.update(topology_owner="nobody"), "name host roles"),
                            (lambda t: t["withdrawal"].update(streams=["UA1_DLQ_{team}"]), "only from the durable class's streams"),
                            (lambda t: t["withdrawal"].update(streams=["UA1_TEAM_WORK_{team}"]), "holds the team_services role's own inbox"),
                            # The copies' inbox shares its byte limit with no other reader's backlog.
                            (lambda t: (t["streams"]["UA1_TEAM_WORK_{team}"]["subjects"].append("ua.v1.{team}.*.work.edge.*"),
                                        t["streams"]["UA1_EDGE_WORK_{team}"].update(subjects=["ua.v1.{team}.*.work.edge.none"])),
                             "a backlog there would refuse every copied kind"),
                            (lambda t: (t["classes"]["durable"]["streams"].append("UA1_SHARED"),
                                        t["withdrawal"].update(streams=["UA1_SHARED"])), "only in per-team streams"),
                            (lambda t: t.pop("pool_controller"), "names a host role that serves pools"),
                            (lambda t: t["pool_controller"].update(role="team_services"), "names a host role that serves pools"),
                            (lambda t: t["pool_controller"].update(stream="UA1_PART_{team}~{partition}"),
                             "holds only the pool queues"),
                            # An agent's consumer in the pool stream would show another host's agent to the controller.
                            (lambda t: t["consumers"]["agent_inbox"].update(stream="UA1_POOL_WORK_{team}"),
                             "holds only the pool queues"),
                            (lambda t: t["streams"]["UA1_POOL_WORK_{team}"]["subjects"].append("ua.v1.{team}.*.work.edge.*"),
                             "holds only the pool queues")):
        transport = copy.deepcopy(TRANSPORT)
        change(transport)
        with pytest.raises(EXPORT.ContractError, match=problem):
            EXPORT.check_stream_management(EXPORT.load_yaml("registry.yaml"), transport)


def test_only_the_pool_controllers_host_reads_every_pool_consumers_information() -> None:
    """README, "Grants for the agents a host runs" (A3): pending counts of its team's pools, never their contents."""

    controller = TRANSPORT["pool_controller"]
    assert controller == {"role": "lead_host", "stream": "UA1_POOL_WORK_{team}"}
    grant = "$JS.API.CONSUMER.INFO.UA1_POOL_WORK_{team}.*"
    assert [role for role in REGISTRY["host_roles"] if grant in role_permissions(role)["publish"]] == ["lead_host"]
    # It reads information only: no pull or acknowledgement on another host's pools.
    lead = expanded("lead_host", pool=["writer"])
    assert "$JS.API.CONSUMER.INFO.UA1_POOL_WORK_team_example.*" in lead
    assert not {subject for subject in lead if "UA1_POOL_WORK" in subject and subject.endswith((".*", ".*.>"))
                and "INFO" not in subject}
    # The stream holds only pool consumers, so the grant shows no agent.
    assert {consumer["stream"] for consumer in TRANSPORT["consumers"].values()
            if consumer["filter"].split(".")[4:6] != ["work", "pool"]}.isdisjoint({controller["stream"]})


def test_outside_agents_cannot_publish_into_worker_pools() -> None:
    edge = json.loads((CONTRACT / "generated" / "permissions" / "edge_adapter.json").read_text(encoding="utf-8"))
    assert "ua.v1.{team}.{self}.work.pool.*" not in edge["publish"]
    # Tasks, results and answers to an agent's inbox; claims and progress to its control queue (any partition).
    assert {"ua.v1.{team}.{self}.work.agent.*.*", "ua.v1.{team}.{self}.work.control.*.*"} <= set(edge["publish"])


# README, "An agent's two queues": the inbox holds what needs a free slot, the control queue the rest.
INBOX_KINDS = {"task.request", "task.result", "task.question", "task.answer", "question.closed", "credential.form.result",
               "tool.setup.result"}
CONTROL_KINDS = {"task.stop", "task.steer", "custody.moved", "custody.confirmed", "access.decision", "task.progress",
                 "task.claimed", "task.handback", "task.account", "task.report", "delivery.refused", "ledger.fact",
                 "wait.ended"}

# README, "Waking the model": these end a wait the task paused on with a local Strands interrupt.
LOCAL_WAIT_ENDS = {"access.decision", "tool.setup.result", "wait.ended"}


def test_a_kind_that_ends_a_local_wait_wakes_the_model() -> None:
    """Resuming the paused tool call continues the model's turn, so these kinds are ``always`` wherever they end it."""

    for name in LOCAL_WAIT_ENDS:
        entry = REGISTRY["kinds"][name]
        assert entry["ledger"].endswith("_wait_closed"), name
        wakes = entry["wakes_model"]
        if isinstance(wakes, dict):
            # Only an access decision's ``waiting`` state leaves the wait open, so only it stays quiet.
            assert {state for state, value in wakes["values"].items() if value != "always"} == {"waiting"}, name
        else:
            assert wakes == "always", name
    # A credential form's result ends no local wait: the lead goes on and sees it at its next turn.
    assert REGISTRY["kinds"]["credential.form.result"]["wakes_model"] == "next_turn"


def test_an_agents_control_queue_holds_every_kind_its_host_takes_at_once() -> None:
    """A stop, a steer, a custody renewal or an access decision never waits behind work the agent cannot start yet."""

    queues = TRANSPORT["agent_queues"]
    assert queues == {"inbox": "work.agent.{agent}", "control": "work.control.{agent}"}
    queued = {name: spec.addresses["agent"] for name, spec in kinds.KINDS.items() if "agent" in spec.addresses}
    assert {name for name, address in queued.items() if address == queues["inbox"]} == INBOX_KINDS
    assert {name for name, address in queued.items() if address == queues["control"]} == CONTROL_KINDS
    for name in INBOX_KINDS:
        assert kinds.KINDS[name].execution_slot and not kinds.KINDS[name].accepted_while_paused, name
    for name in CONTROL_KINDS:
        assert not kinds.KINDS[name].execution_slot and kinds.KINDS[name].accepted_while_paused, name
    # Each queue has its own consumer, and an agent's host may read both.
    # Both consumers are in the agent's partition stream, whose consumers its host reads by any name.
    for role in ("lead_host", "worker_host"):
        publish = role_permissions(role)["publish"]
        for consumer in ("agent_inbox", "agent_control"):
            spec = TRANSPORT["consumers"][consumer]
            assert spec["stream"] == "UA1_PART_{team}~{partition}"
            assert f"$JS.API.CONSUMER.MSG.NEXT.{spec['stream']}.*" in publish
            assert f"$JS.ACK.{spec['stream']}.*.>" in publish


@pytest.mark.parametrize(
    ("change", "problem"),
    [
        # In the inbox a custody renewal for the task holding the slot could wait behind new tasks.
        (lambda r: r["kinds"]["custody.confirmed"].update(address=["work.agent.{agent}", "work.edge.{edge}"]),
         "goes to the agent's control queue"),
        # On the control queue a new task would be taken while no slot is free.
        (lambda r: r["kinds"]["task.answer"].update(address=["work.control.{agent}", "work.edge.{edge}"]),
         "waits in the agent's inbox"),
        (lambda r: r["kinds"]["task.stop"]["admission"].update(accepted_while_paused=False), "accepted while paused"),
        (lambda r: r["kinds"]["task.answer"]["admission"].update(accepted_while_paused=True), "does not read its inbox"),
    ],
)
def test_a_kind_sent_to_an_agent_waits_in_its_inbox_only_when_it_needs_a_free_slot(change, problem) -> None:
    registry = copy.deepcopy(EXPORT.load_yaml("registry.yaml"))
    change(registry)
    with pytest.raises(EXPORT.ContractError, match=re.escape(problem)):
        EXPORT.check_registry(registry, TRANSPORT, EXPORT.load_yaml("team-topologies.yaml"), loaded_schemas())


def test_a_receiver_role_gets_only_the_addresses_it_serves() -> None:
    """team services receive task.request's copy on work.team, not the agent and pool inboxes (README, "Durable copies")."""

    services = json.loads((CONTRACT / "generated" / "permissions" / "team_services.json").read_text(encoding="utf-8"))
    buckets = EXPORT.key_value_grants(TRANSPORT)["team_services"] | EXPORT.object_store_grants(TRANSPORT)["team_services"]
    consumers = {subject.split(".")[-1] if not subject.startswith("$JS.ACK.") else subject.split(".")[3]
                 for subject in services["publish"]
                 if subject.startswith(("$JS.API.CONSUMER.INFO.", "$JS.API.CONSUMER.MSG.NEXT.", "$JS.ACK."))
                 and subject not in buckets}
    # Their inbox's copies, dead-letter notices, and delivery-limit advisories (README, "Dead letters").
    assert consumers == {
        TRANSPORT["consumers"]["team_services"]["name"],
        TRANSPORT["consumers"]["dead_letters"]["name"],
        TRANSPORT["delivery_advisories"]["consumers"]["team_services"]["name"],
    }
    listed_streams = {subject.removeprefix("$JS.API.CONSUMER.LIST.")
                      for subject in services["publish"] if subject.startswith("$JS.API.CONSUMER.LIST.")}
    assert listed_streams == set(TRANSPORT["withdrawal"]["streams"])


def test_asyncapi_describes_both_operations_for_every_kind_and_destination() -> None:
    """One channel per address; each kind it carries has a send and a receive operation there."""

    document = json.loads((CONTRACT / "generated" / "asyncapi.json").read_text(encoding="utf-8"))
    operations = document["operations"]
    for name, entry in REGISTRY["kinds"].items():
        key = name.replace(".", "_")
        for address in EXPORT.entry_addresses(entry):
            is_copy = address in entry.get("copy_to", [])
            channel_id = EXPORT.channel_name(address)
            assert document["channels"][channel_id]["address"] == EXPORT.full_subject(address, "{sender}")
            assert key in document["channels"][channel_id]["messages"]
            for action in ("send", "receive"):
                operation = operations[f"{action}_{key}_{'copy_' if is_copy else ''}{EXPORT.audience_target(address)}"]
                assert operation["channel"] == {"$ref": f"#/channels/{channel_id}"}
                assert operation["messages"] == [{"$ref": f"#/channels/{channel_id}/messages/{key}"}]
                assert operation.get("x-ua-copy", False) is is_copy
                if "reply" in entry:
                    assert operation["reply"]["messages"] == [{"$ref": f"#/channels/reply_inbox/messages/{key}_reply"}]
                else:
                    assert "reply" not in operation


def test_reassignment_preserves_the_task_but_changes_the_dispatch_key() -> None:
    original = fixtures.example_frame("task.request", "to-pool")
    replacement = fixtures.example_frame("task.request", "reassignment")
    assert replacement["body"]["task_id"] == original["body"]["task_id"]
    assert replacement["idempotency_key"] != original["idempotency_key"]


@pytest.mark.parametrize(
    ("kind", "example_name", "id_pointer"),
    [
        ("credential.form.result", "full", "/body/form_id"),
        ("tool.setup.result", "full", "/body/setup_request_id"),
    ],
)
def test_gateway_result_idempotency_keys_vary_by_receiving_lead(
    kind: str, example_name: str, id_pointer: str
) -> None:
    """Resending a form or setup result to a replacement lead produces a distinct Nats-Msg-Id."""

    assert kinds.KINDS[kind].idempotency == (id_pointer, "/audience/id")
    frame = fixtures.example_frame(kind, example_name)
    same_lead = copy.deepcopy(frame)
    other_lead = copy.deepcopy(frame)
    other_lead["audience"]["id"] = "lead_replacement"
    key_1 = expected_idempotency_key(same_lead, kinds.KINDS[kind], False, None)
    key_2 = expected_idempotency_key(other_lead, kinds.KINDS[kind], False, None)
    assert key_1 == frame["idempotency_key"]
    assert key_2 != key_1


def test_a_copy_and_its_original_carry_different_keys_and_the_copy_has_no_receiver_rules() -> None:
    """The broker drops repeats of one Nats-Msg-Id across the whole stream (README, "Durable copies")."""

    original = fixtures.example_frame("task.result", "completed")
    copy_frame = fixtures.example_frame("task.result", "copy-to-team-services")
    assert copy_frame["body"] == original["body"] and copy_frame["audience"]["target"] == "team_services"
    assert copy_frame["idempotency_key"] != original["idempotency_key"]
    assert copy_frame["causation_id"] == original["message_id"]
    fixtures.verify(json.dumps(copy_frame).encode(), copy_frame)
    assert "team_services" not in kinds.KINDS["task.result"].receivers
    assert kinds.KINDS["task.result"].copies == ("team_services",)


@pytest.mark.parametrize(("change", "problem"), [
    ({"idempotency": ["/body/no_such_field"]}, "names no string or integer field"),
    ({"idempotency": ["/body/assumptions"]}, "names no string or integer field"),
    ({"idempotency": "task_result:<task_id>"}, "lists the JSON pointers"),
    ({"copy_to": ["work.agent.{agent}"]}, "two of its addresses deliver to one audience target"),
    ({"copy_to": ["work.pool.{pool}"]}, "copies go only to"),
    ({"receivers": ["lead_host", "gateway", "edge_adapter", "scheduler"]}, "serve none of its addresses"),
    ({"body_rules": [{"unique": "/body/summary"}]}, "is not a unique, requires, forbids, any_of, allowed or ends_within rule"),
    ({"body_rules": [{"requires": "/body/no_such_field", "when": [{"at": "/body/sequence", "is": 1}]}]}, "is not a unique"),
    ({"body_rules": [{"any_of": ["/body/summary"]}]}, "is not a unique"),
    ({"body_rules": [{"forbids": "/body/no_such_field", "when": [{"at": "/body/sequence", "is": 1}]}]}, "is not a unique"),
    ({"body_rules": [{"forbids": "/body/summary", "when": []}]}, "is not a unique"),
    ({"authority": "optional"}, "state authority_binding"),
    ({"senders_by_address": {"work.pool.{pool}": ["lead_host"]}}, "narrows the senders of one of its own addresses"),
    ({"topology_edge": ["up", "none"]}, "or none alone"),
    ({"wakes_model": {"by": "outcome.stat", "values": {"completed": "next_turn"}}}, "must name a body oneOf"),
    ({"wakes_model": {"by": "outcome.state", "values": {"completed": "next_turn", "failed": "always"}}}, "must name a body oneOf"),
    ({"body_rules": [{"unique": "/body/outcome/artifacts", "by": "no_such_member"}]}, "is not a unique"),
    ({"body_rules": [{"requires": "/body/summary", "when": [{"at": "/body/outcome/state", "is": "untill"}]}]}, "is not a unique"),
    # An allowed rule names values its field can hold, each once, under at least one condition.
    ({"body_rules": [{"allowed": "/body/outcome/state", "values": ["complete"], "when": [{"at": "/body/sequence", "is": 1}]}]},
     "is not a unique"),
    ({"body_rules": [{"allowed": "/body/outcome/state", "values": ["completed", "completed"],
                      "when": [{"at": "/body/sequence", "is": 1}]}]}, "is not a unique"),
    ({"body_rules": [{"allowed": "/body/outcome/state", "values": ["completed"], "when": []}]}, "is not a unique"),
    ({"body_rules": [{"allowed": "/body/no_such_field", "values": ["completed"], "when": [{"at": "/body/sequence", "is": 1}]}]},
     "is not a unique"),
    ({"idempotency": ["/body/summary"]}, "names no part every frame carries"),
    ({"senders": ["gateway"], "senders_by_address": {}}, "not a topology check"),
    # A work ledger never closes a wait no kind opens.
    ({"ledger": "orphan_wait_closed"}, "has no orphan_wait_open in any kind"),
])
def test_the_generator_refuses_broken_key_parts_copies_and_idle_receivers(change: dict, problem: str) -> None:
    registry = copy.deepcopy(EXPORT.load_yaml("registry.yaml"))
    registry["kinds"]["task.result"].update(change)
    with pytest.raises(EXPORT.ContractError, match=problem):
        EXPORT.check_registry(registry, TRANSPORT, EXPORT.load_yaml("team-topologies.yaml"), loaded_schemas())


@pytest.mark.parametrize("rule", [
    {"ends_within": "/body/custody_window/ends_at", "of": "/issued_at", "seconds": 604800},
    {"ends_within": "/body/access_list/ends_at", "of": "/body/access_list/issued_at", "seconds": 1},
])
def test_the_generator_accepts_an_ends_within_rule_between_timestamps(rule: dict) -> None:
    registry = copy.deepcopy(EXPORT.load_yaml("registry.yaml"))
    registry["kinds"]["custody.confirmed"]["body_rules"] = [rule]
    EXPORT.check_registry(registry, TRANSPORT, EXPORT.load_yaml("team-topologies.yaml"), loaded_schemas())


@pytest.mark.parametrize("rule", [
    {"ends_within": "/body/task_id", "of": "/issued_at", "seconds": 60},                         # not a timestamp
    {"ends_within": "/body/custody_window/ends_at", "of": "/body/task_id", "seconds": 60},       # nor this
    {"ends_within": "/body/custody_window/ends_at", "of": "/subject", "seconds": 60},            # a frame field, not a time
    {"ends_within": "/body/custody_window/ends_at", "of": "/issued_at", "seconds": 0},           # no span
    {"ends_within": "/body/custody_window/ends_at", "of": "/issued_at", "seconds": "604800"},    # not a whole number
    {"ends_within": "/body/custody_window/ends_at", "of": "/body/custody_window/ends_at", "seconds": 60},
    {"ends_within": "/body/custody_window/ends_at", "of": "/issued_at"},
])
def test_the_generator_refuses_a_broken_ends_within_rule(rule: dict) -> None:
    registry = copy.deepcopy(EXPORT.load_yaml("registry.yaml"))
    registry["kinds"]["custody.confirmed"]["body_rules"] = [rule]
    with pytest.raises(EXPORT.ContractError, match="is not a unique, requires, forbids, any_of, allowed or ends_within rule"):
        EXPORT.check_registry(registry, TRANSPORT, EXPORT.load_yaml("team-topologies.yaml"), loaded_schemas())


def test_an_allowed_rule_checks_a_single_value_and_each_item_of_a_list() -> None:
    """README, "What bodies carry": under its conditions the field, or each item of a list, holds one of the values."""

    spec = dataclasses.replace(kinds.KINDS["task.result"], body_rules=(
        {"allowed": "/body/outcome/state", "values": ["completed"], "when": [{"at": "/body/sequence", "is": 2}]},
        {"allowed": "/body/tags", "values": ["a", "b"], "when": [{"at": "/body/sequence", "is": 2}]},
    ))
    check = wire_frame._check_body_rules  # noqa: SLF001 - the rule check itself, without a signed frame
    check({"body": {"sequence": 1, "outcome": {"state": "failed"}}}, spec)  # its condition does not hold
    check({"body": {"sequence": 2, "outcome": {"state": "completed"}, "tags": ["b", "a"]}}, spec)
    check({"body": {"sequence": 2}}, spec)  # an absent field holds no other value
    for body, at in (({"sequence": 2, "outcome": {"state": "failed"}}, "/body/outcome/state"),
                     ({"sequence": 2, "outcome": {"state": "completed"}, "tags": ["a", "c"]}, "/body/tags")):
        with pytest.raises(FrameRefused) as refused:
            check({"body": body}, spec)
        assert (refused.value.code, refused.value.at) == ("invalid_body", at)


def test_a_forbids_rule_refuses_the_field_only_while_its_conditions_hold() -> None:
    """README, "What bodies carry": an old-format set-aside's notice claims nothing for the message."""

    spec = kinds.KINDS["dlq.notice"]
    check = wire_frame._check_body_rules  # noqa: SLF001 - the rule check itself, without a signed frame
    claimed = {"kind": "task.request"}
    check({"body": {"reason": "malformed", "claimed": claimed, "pointer": "/body"}}, spec)
    check({"body": {"reason": "upgrade_old_format"}}, spec)
    for field, value in (("claimed", claimed), ("pointer", "/body")):
        with pytest.raises(FrameRefused) as refused:
            check({"body": {"reason": "upgrade_old_format", field: value}}, spec)
        assert (refused.value.code, refused.value.at) == ("invalid_body", f"/body/{field}")


def test_an_ends_within_rule_allows_the_whole_span_and_not_a_millisecond_more() -> None:
    """README, "What bodies carry": a custody window ends at most 7 days after the frame that carries it was issued."""

    spec = kinds.KINDS["custody.confirmed"]
    check = wire_frame._check_body_rules  # noqa: SLF001 - the rule check itself, without a signed frame

    def frame(ends_at: str) -> dict:
        return {"issued_at": "2026-10-22T04:30:00.000Z",
                "body": {"custody_window": {"renewed_by": "reconnection", "ends_at": ends_at}}}

    check(frame("2026-10-29T04:30:00.000Z"), spec)
    check({"issued_at": "2026-10-22T04:30:00.000Z", "body": {"custody_window": {"renewed_by": "host_record", "seconds": 300}}},
          spec)  # a window renewed by host record writes has no end to bound
    with pytest.raises(FrameRefused) as refused:
        check(frame("2026-10-29T04:30:00.001Z"), spec)
    assert (refused.value.code, refused.value.at) == ("invalid_body", "/body/custody_window/ends_at")


def drop_notice_reason(_registry: dict, _transport: dict, schemas: dict) -> None:
    schemas["bodies/dlq.notice.schema.json"]["properties"]["reason"]["enum"].remove("bad_authority")


def add_temporary_notice_reason(_registry: dict, _transport: dict, schemas: dict) -> None:
    schemas["bodies/dlq.notice.schema.json"]["properties"]["reason"]["enum"].append("revocations_not_current")


def temporary_flag(value: object):
    def change(registry: dict, _transport: dict, _schemas: dict) -> None:
        registry["verification_refusals"][0]["temporary"] = value
    return change


def host_ttl(ttl: int | None):
    def change(registry: dict, _transport: dict, _schemas: dict) -> None:
        registry["state_records"]["host"].pop("ttl_seconds")
        if ttl is not None:
            registry["state_records"]["host"]["ttl_seconds"] = ttl
    return change


def proof_of_possession_on(kind: str):
    def change(registry: dict, _transport: dict, _schemas: dict) -> None:
        registry["kinds"][kind]["verification"] = "proof_of_possession"
    return change


def overlap(seconds: int):
    def change(registry: dict, _transport: dict, _schemas: dict) -> None:
        registry["certificate_overlap_seconds"] = seconds
    return change


def scope_pattern(_registry: dict, _transport: dict, schemas: dict) -> None:
    schemas["common.schema.json"]["$defs"]["scope_id"]["pattern"] = "^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$"


def pool_token(registry: dict, _transport: dict, _schemas: dict) -> None:
    del registry["kinds"]["task.request"]["authority_by_address"]


def notice_reader(registry: dict, _transport: dict, _schemas: dict) -> None:
    registry["kinds"]["dlq.notice"]["receivers"] = ["team_services", "installation_authority"]


@pytest.mark.parametrize(("change", "problem"), [
    (drop_notice_reason, "names every verification refusal"),
    (add_temporary_notice_reason, "names no temporary refusal"),
    (temporary_flag(False), "optionally temporary: true"),
    (host_ttl(None), "ttl_seconds is its bucket's"),
    (host_ttl(60), "ttl_seconds is its bucket's"),
    (proof_of_possession_on("agent.pause"), "proves possession"),
    (overlap(0), "certificate_overlap_seconds"),
    (overlap(86400), "certificate_overlap_seconds"),
    (scope_pattern, "scope_id must allow"),
    (notice_reader, "serve none of its addresses"),
    (pool_token, "carries no authority token"),
])
def test_the_generator_refuses_records_and_notices_that_break_the_contract(change, problem: str) -> None:
    registry, transport, schemas = (copy.deepcopy(EXPORT.load_yaml("registry.yaml")), copy.deepcopy(TRANSPORT),
                                    copy.deepcopy(loaded_schemas()))
    change(registry, transport, schemas)
    with pytest.raises(EXPORT.ContractError, match=problem):
        EXPORT.check_registry(registry, transport, EXPORT.load_yaml("team-topologies.yaml"), schemas)


def reply_variant(schemas: dict, kind: str, outcome: str) -> dict:
    """The alternative of a kind's reply schema with this outcome.

    If the alternative is a shared ``$ref``, materializes a deep copy inline in
    ``reply["oneOf"]`` so test mutations stay local to ``kind`` and ``oneOf.remove(...)`` works.
    """

    reply_file = REGISTRY["kinds"][kind]["reply"]["body"]
    reply = schemas[reply_file]
    resolver = EXPORT.ModelWriter(schemas)
    for index, (_vfile, resolved) in enumerate(EXPORT.alternatives(resolver, reply_file, reply)):
        if resolved["properties"]["outcome"]["const"] == outcome:
            if "$ref" in reply["oneOf"][index]:
                reply["oneOf"][index] = copy.deepcopy(resolved)
            return reply["oneOf"][index]
    raise StopIteration(f"{kind} reply has no outcome {outcome!r}")


def drop_reply_outcome(registry: dict, schemas: dict, kind: str, outcome: str) -> None:
    """Remove an outcome from both the registry's error list and the reply schema, so the two still agree."""

    registry["kinds"][kind]["reply"]["errors"].remove(outcome)
    schemas[registry["kinds"][kind]["reply"]["body"]]["oneOf"].remove(reply_variant(schemas, kind, outcome))


def covered(registry: dict, kind: str, **value) -> None:
    registry["kinds"][kind]["covered_change"] = value


COVERED_CHANGE_BREAKS = {
    "unknown record kind": (lambda r, s: covered(r, "memory.replace", record_kind="memory",
                                                  seen_version="required_for_request_writers"),
                            "covered_change is {record_kind, seen_version}"),
    "unknown version rule": (lambda r, s: covered(r, "memory.replace", record_kind="memory_fact", seen_version="sometimes"),
                             "covered_change is {record_kind, seen_version}"),
    "not a mapping": (lambda r, s: r["kinds"]["memory.replace"].update(covered_change="memory_fact"),
                      "covered_change is {record_kind, seen_version}"),
    "an unknown field": (lambda r, s: covered(r, "memory.undo", record_kind="memory_fact", seen_version="none",
                                              checked=True),
                         "covered_change is {record_kind, seen_version}"),
    "record kinds repeated": (lambda r, s: r["covered_record_kinds"].append("schedule"), "lists distinct snake_case names"),
    "a durable kind": (lambda r, s: covered(r, "task.stop", record_kind="schedule", seen_version="none"),
                       "only request/reply operations"),
    "required but the body may leave it out": (lambda r, s: s["bodies/schedules.pause.schema.json"]["required"].remove("seen_version"),
                                               "seen_version required needs a body whose seen_version is required, not optional"),
    "for request writers but the body requires it": (lambda r, s: s["bodies/memory.replace.schema.json"]["required"].append("seen_version"),
                                                     "is optional, not required"),
    "optional but required": (lambda r, s: covered(r, "knowledge.write", record_kind="knowledge_page", seen_version="required"),
                              "is required, not optional"),
    "none but the body has it": (lambda r, s: s["bodies/memory.create.schema.json"]["properties"].update(
        seen_version={"$ref": "../common.schema.json#/$defs/record_version"}), "is absent, not optional"),
    "the current version is optional": (lambda r, s: reply_variant(s, "heartbeat_items.update", "changed_since_read")["required"].remove(
        "current_version"), "changed_since_read with a required current_version"),
    "no stale refusal": (lambda r, s: drop_reply_outcome(r, s, "objectives.pause", "changed_since_read"),
                         "changed_since_read with a required current_version"),
    "an agent's missing version has no refusal": (lambda r, s: drop_reply_outcome(r, s, "memory.delete", "invalid_request"),
                                                  "so its reply offers invalid_request"),
    "a covered create left unmarked": (lambda r, s: r["kinds"]["memory.create"].pop("covered_change"),
                                       "which only covered changes give"),
    "a key made from the message id": (lambda r, s: r["kinds"]["memory.replace"].update(idempotency=["/message_id"]),
                                       "/message_id changes with every frame"),
    "a key made from the issue time": (lambda r, s: r["kinds"]["schedules.pause"].update(idempotency=["/body/request_id", "/issued_at"]),
                                       "/issued_at changes with every frame"),
}


@pytest.mark.parametrize(("change", "problem"), COVERED_CHANGE_BREAKS.values(), ids=COVERED_CHANGE_BREAKS.keys())
def test_the_generator_refuses_covered_changes_that_disagree_with_their_schemas(change, problem: str) -> None:
    registry = copy.deepcopy(EXPORT.load_yaml("registry.yaml"))
    schemas = copy.deepcopy(CONTRACT_SCHEMAS)
    change(registry, schemas)
    with pytest.raises(EXPORT.ContractError, match=re.escape(problem)):
        EXPORT.check_registry(registry, TRANSPORT, EXPORT.load_yaml("team-topologies.yaml"), schemas)


def rename_ok(registry: dict, schemas: dict) -> None:
    reply_variant(schemas, "tasks.remove", "ok")["properties"]["outcome"]["const"] = "done"
    registry["kinds"]["tasks.remove"]["reply"]["errors"].append("done")


REPLY_ERROR_BREAKS = {
    "a code the reply schema lacks": lambda r, s: r["kinds"]["knowledge.freeze"]["reply"]["errors"].append("page_exists"),
    "an outcome the list leaves out": lambda r, s: r["kinds"]["tasks.remove"]["reply"]["errors"].remove("not_found"),
    "a code listed twice": lambda r, s: r["kinds"]["tasks.remove"]["reply"]["errors"].append("not_found"),
    "a reply without ok": rename_ok,
}


@pytest.mark.parametrize("change", REPLY_ERROR_BREAKS.values(), ids=REPLY_ERROR_BREAKS.keys())
def test_reply_errors_are_the_reply_schemas_outcomes_other_than_ok(change) -> None:
    registry = copy.deepcopy(EXPORT.load_yaml("registry.yaml"))
    schemas = copy.deepcopy(CONTRACT_SCHEMAS)
    change(registry, schemas)
    with pytest.raises(EXPORT.ContractError, match="reply errors .* must be the reply schema's outcomes|one of them ok"):
        EXPORT.check_registry(registry, TRANSPORT, EXPORT.load_yaml("team-topologies.yaml"), schemas)


@pytest.mark.parametrize(("kind", "role", "edge", "given_by_person", "allowed"), [
    ("task.result", "lead", "person", False, True),     # the lead answers the person (forwarded-as-is)
    ("task.question", "lead", "person", False, True),   # the lead asks the person
    ("task.result", "worker", "up", False, True),       # a worker answers its lead
    ("task.answer", "lead", "down", False, True),       # the lead answers its worker
    ("task.request", "lead", "out", False, True),       # the lead delegates to an outside agent
    ("task.question", "worker", "sideways", False, False),  # hub and spoke: workers do not ask each other
    ("task.result", "worker", "person", False, False),  # delegated work reports through the lead
    ("task.result", "worker", "person", True, True),    # a run of the person's own schedule reports to them
    ("task.progress", "lead", "person", True, False),   # progress has no person edge
    ("access.request", "worker", "up", False, True),    # to the team services: not a topology check
])
def test_edges_follow_the_kind_and_the_senders_role(kind: str, role: str, edge: str, given_by_person: bool,
                                                    allowed: bool) -> None:
    assert topology.edge_allowed(kind, "hub_and_spoke", role, edge, given_by_person=given_by_person) is allowed


@pytest.mark.parametrize("name", sorted(topology.TOPOLOGIES))
def test_a_tasks_requester_may_probe_its_holder_whatever_its_role(name: str) -> None:
    """GEN-6, decision 70: worker hosts send task.probe, and every topology lets a worker's watchdog do so."""

    assert "worker_host" in kinds.KINDS["task.probe"].senders
    for role in ("lead", "worker"):
        assert topology.edge_allowed("task.probe", name, role, "down") is True
    # Only the requester's kinds: a worker still gives no other work down in hub and spoke.
    if name == "hub_and_spoke":
        assert topology.edge_allowed("agent.pause", name, "worker", "down") is False
        assert topology.edge_allowed("task.answer", name, "worker", "down") is False
    assert topology.edge_allowed("task.probe", name, "worker", "sideways") is False


@pytest.mark.parametrize("kinds", [["task.no_such_kind"], ["task.result"]])
def test_requester_kinds_name_kinds_that_are_sent_down(kinds: list[str]) -> None:
    topologies = copy.deepcopy(EXPORT.load_yaml("team-topologies.yaml"))
    topologies["requester_kinds"] = kinds
    with pytest.raises(EXPORT.ContractError, match="requester_kinds names"):
        EXPORT.check_registry(EXPORT.load_yaml("registry.yaml"), TRANSPORT, topologies, loaded_schemas())


@pytest.mark.parametrize("kind", ["agent.resume", "agent.exit", "agent.status", "task.probe"])
def test_a_kind_agent_hosts_send_to_an_agent_names_its_edges(kind: str) -> None:
    """The lead sends these to an agent's address, like agent.pause; none would skip the receiver's edge check."""

    registry = copy.deepcopy(EXPORT.load_yaml("registry.yaml"))
    assert registry["kinds"][kind]["topology_edge"] == "down"
    registry["kinds"][kind]["topology_edge"] = "none"
    with pytest.raises(EXPORT.ContractError, match="so it is a topology check"):
        EXPORT.check_registry(registry, TRANSPORT, EXPORT.load_yaml("team-topologies.yaml"), loaded_schemas())


def test_a_lead_control_sent_to_several_agents_gets_one_key_per_agent() -> None:
    """One request id resumes two agents; a key without the audience would answer the second from the first's outcome."""

    for kind in ("agent.pause", "agent.resume", "agent.exit"):
        frames = [json.loads(path.read_text(encoding="utf-8")) for path in sorted((EXAMPLES / "valid" / kind).glob("*.json"))]
        assert len({frame["body"]["request_id"] for frame in frames}) == 1, kind
        assert len({frame["audience"]["id"] for frame in frames}) == len(frames) > 1, kind
        assert len({frame["idempotency_key"] for frame in frames}) == len(frames), kind


def test_a_token_binding_must_name_a_field_every_body_carries() -> None:
    registry = copy.deepcopy(EXPORT.load_yaml("registry.yaml"))
    registry["kinds"]["tool.setup.request"]["authority_binding"] = {"type": "root_task", "at": "/body/delivery_ref"}
    with pytest.raises(EXPORT.ContractError, match="names no field every body carries"):
        EXPORT.check_registry(registry, TRANSPORT, EXPORT.load_yaml("team-topologies.yaml"), loaded_schemas())


GATEWAY_COMMAND = {"type": "command", "at": "/body/request_id", "senders": ["gateway"]}


@pytest.mark.parametrize(("kind", "binding", "problem"), [
    ("tasks.cancel", {"type": "command"}, "give its binding `at`"),                       # a command names its id
    ("tasks.cancel", {"type": ["command", "root_task"]}, "is a binding"),                 # one type per binding
    ("tasks.cancel", {"type": "person", "at": "/body/request_id"}, "is a binding"),       # an unknown type
    ("objectives.create", [{"type": "root_task"}, {"type": "root_task"}], "each with its own type"),
    ("memory.delete", [dict(GATEWAY_COMMAND, senders=["scheduler"]), {"type": "root_task"}], "some of the kind's senders"),
    ("memory.delete", [GATEWAY_COMMAND, {"type": "root_task", "senders": ["lead_host"]}], "worker_host sends it"),
])
def test_token_bindings_name_known_types_and_who_presents_them(kind: str, binding, problem: str) -> None:
    registry = copy.deepcopy(EXPORT.load_yaml("registry.yaml"))
    registry["kinds"][kind]["authority_binding"] = binding
    with pytest.raises(EXPORT.ContractError, match=problem):
        EXPORT.check_registry(registry, TRANSPORT, EXPORT.load_yaml("team-topologies.yaml"), loaded_schemas())


def test_a_command_token_lasts_no_longer_than_other_tokens() -> None:
    registry = copy.deepcopy(EXPORT.load_yaml("registry.yaml"))
    registry["command_token_max_seconds"] = registry["authority_token_max_seconds"] + 1
    with pytest.raises(EXPORT.ContractError, match="command_token_max_seconds"):
        EXPORT.check_registry(registry, TRANSPORT, EXPORT.load_yaml("team-topologies.yaml"), loaded_schemas())


# The four root-task authority-token request id forms (README, "On behalf of a person"),
# by prefix: gateway message-bound requests (access_control.ownership), vouched scheduled
# runs (custom_agents.schedule_permits and team_services.scheduler), unvouched scheduled
# runs whose resolved roles are empty (team_services.scheduler), and other root-task
# tokens such as upload-free gateway requests and scheduler-signed system work
# (custom_transport.protocol1.authority_tokens).
REQUEST_ID_FORMS = {
    MESSAGE_CONTEXT_ID_PREFIX: rf"{MESSAGE_CONTEXT_ID_PREFIX}_[0-9a-f]{{64}}",
    SCHEDULE_RUN_ID_PREFIX: rf"{SCHEDULE_RUN_ID_PREFIX}_[0-9a-f]{{{RANDOM_ID_SUFFIX_LENGTH}}}",
    UNVOUCHED_RUN_CONTEXT_PREFIX.rstrip("_"): rf"{UNVOUCHED_RUN_CONTEXT_PREFIX}[0-9a-f]{{{RANDOM_ID_SUFFIX_LENGTH}}}",
    "task_context": rf"task_context_[0-9a-f]{{{RANDOM_ID_SUFFIX_LENGTH}}}",
}


def test_only_a_root_task_token_names_the_persons_request_and_it_must() -> None:
    """README, "On behalf of a person": a root-task token carries request_id; command and access-request tokens do not."""

    token = fixtures.example_frame("task.request", "for-person")["authority"]
    # A person's chat request: the gateway's message-bound context id (request_context_id).
    assert re.fullmatch(REQUEST_ID_FORMS[MESSAGE_CONTEXT_ID_PREFIX], token["bound_to"]["request_id"])
    models.AuthorityToken.model_validate(token)
    bound = token["bound_to"]
    refused = ({key: value for key, value in bound.items() if key != "request_id"},  # a root task without it
               {**bound, "type": "command"}, {**bound, "type": "access_request"})  # other bindings with it
    for bound_to in refused:
        with pytest.raises(ValidationError):
            models.AuthorityToken.model_validate({**token, "bound_to": bound_to})
    models.AuthorityToken.model_validate({**token, "bound_to": {"type": "command", "id": "cmd_1"}})

    # Frame examples carry every binding the schema has, and every example token bound to a
    # root task names its request in one of today's context id forms, each form at least once.
    frames = [json.loads(path.read_text(encoding="utf-8")) for path in valid_examples()]
    assert {frame["authority"]["bound_to"]["type"] for frame in frames if "authority" in frame} == \
        set(EXPORT.token_binding_types(loaded_schemas()))
    root_task = [token for frame in frames for _, token in carried_tokens(frame, "")
                 if token["bound_to"]["type"] == "root_task"]
    assert len(root_task) > 100
    forms = {next((prefix for prefix, form in REQUEST_ID_FORMS.items() if re.fullmatch(form, request_id)), request_id)
             for request_id in (token["bound_to"]["request_id"] for token in root_task)}
    assert forms == set(REQUEST_ID_FORMS)
    # The signing vectors cover a token with a request id and one without.
    assert {vector["token"]["bound_to"]["type"]: "request_id" in vector["token"]["bound_to"]
            for vector in VECTORS["authority_tokens"]} == {"root_task": True, "command": False}
    case = json.loads((EXAMPLES / "invalid" / "root-task-token-without-request-id.json").read_text(encoding="utf-8"))
    assert (case["refusal"], case["at"]) == ("malformed", "/authority/bound_to/request_id")


@pytest.mark.parametrize(("binding", "edit"), [
    ("root_task", lambda variant: variant["required"].remove("request_id")),
    ("command", lambda variant: variant["properties"].update(request_id={"$ref": "#/$defs/record_id"})),
])
def test_the_generator_keeps_the_request_id_on_root_task_tokens_only(binding: str, edit) -> None:
    schemas = copy.deepcopy(loaded_schemas())
    bound_to = schemas["common.schema.json"]["$defs"]["authority_token"]["properties"]["bound_to"]
    edit(next(variant for variant in bound_to["oneOf"] if variant["properties"]["type"]["const"] == binding))
    with pytest.raises(EXPORT.ContractError, match="carries and requires request_id"):
        EXPORT.check_registry(EXPORT.load_yaml("registry.yaml"), TRANSPORT, EXPORT.load_yaml("team-topologies.yaml"), schemas)


def role_permissions(role: str) -> dict:
    return json.loads((CONTRACT / "generated" / "permissions" / f"{role}.json").read_text(encoding="utf-8"))


def test_agent_queues_and_debug_settings_are_reached_only_through_the_team_services() -> None:
    """README, "Relays to an agent's host": the gateway asks the team services, which pass the command on."""

    relayed = ("tasks.list", "tasks.list_finished", "tasks.remove", "tasks.purge", "debug.dump")
    for kind in relayed:
        assert kinds.KINDS[kind].senders_by_target == {"team_services": ("gateway",), "agent": ("team_services",)}
    gateway, services = role_permissions("gateway"), role_permissions("team_services")
    assert "ua.v1.{team}.{self}.svc.team" in gateway["publish"]
    assert "ua.v1.{team}.{self}.ctl.agent.*.*" in services["publish"]
    for host in ("lead_host", "worker_host"):
        assert "ua.v1.{team}.*.ctl.agent.*.{partition}" in role_permissions(host)["subscribe"]
    # Operations share their address, and the gateway sends other agent controls there,
    # so the agent's host, not NATS, refuses a relayed kind straight from the gateway.
    case = json.loads((EXAMPLES / "invalid" / "tasks-list-from-the-gateway-to-an-agent.json").read_text(encoding="utf-8"))
    assert (case["refusal"], case["at"]) == ("wrong_sender", "/kind")


def test_a_refused_request_is_answered_with_its_code_and_known_pointer_only() -> None:
    """README, "Refused requests": an unsigned answer that only stops the requester waiting."""

    from custom_messages.wire.refusals import REFUSAL_AT_HEADER, REFUSAL_HEADER, refusal_headers

    pause = fixtures.example_frame("agent.pause")
    pause["body"]["dear_bob_my_password_is_hunter2"] = 1
    with pytest.raises(FrameRefused) as refused:
        fixtures.verify(fixtures.resign(pause), pause)
    assert refusal_headers(refused.value) == {REFUSAL_HEADER: "invalid_body", REFUSAL_AT_HEADER: "/body"}
    readme = " ".join((CONTRACT / "README.md").read_text(encoding="utf-8").split())
    assert f"`{REFUSAL_HEADER}`, the refusal code" in readme and f"`{REFUSAL_AT_HEADER}`, the refusal's pointer" in readme


@pytest.mark.parametrize(("request_subject", "reply_subject"), [
    ("ua.v1.team_example.worker-host-1.svc.team", "_INBOX.worker-host-1.abc"),
    ("ua.v1.team_example.worker-host-1.svc.team", "_INBOX.worker-host-1.abc.7"),
    ("ua.v1.team_example.gateway-1.ctl.agent.lead", "_INBOX.gateway-1.Zq9-x_1"),
    ("ua.v1._install.new-host-1.svc", "_INBOX.new-host-1.join"),
])
def test_a_receiver_answers_on_the_requesters_own_inbox(request_subject: str, reply_subject: str) -> None:
    """README, "Answering only the requester's inbox": the sender slot of the request's subject owns the inbox."""

    assert wire_frame.answer_subject(request_subject, reply_subject) == reply_subject


@pytest.mark.parametrize(("request_subject", "reply_subject"), [
    # Where the answer would be written with the receiver's rights.
    ("ua.v1.team_example.worker-host-1.svc.team", "$JS.API.STREAM.DELETE.KV_UA1_CERTS"),
    ("ua.v1._install.new-host-1.svc", "$JS.API.STREAM.DELETE.UA1_TEAM_WORK_team_example"),
    ("ua.v1.team_example.worker-host-1.svc.team", "$KV.UA1_LOCKS.team_services.team_example"),
    ("ua.v1.team_example.gateway-1.ctl.agent.lead", "ua.v1.team_example.gateway-1.work.agent.lead"),
    # Another runtime's inbox, or an inbox prefix that only starts like the requester's.
    ("ua.v1.team_example.worker-host-1.svc.team", "_INBOX.lead-host-1.abc"),
    ("ua.v1.team_example.worker-host-1.svc.team", "_INBOX.worker-host-10.abc"),
    # The inbox itself without a token, wildcards and empty tokens.
    ("ua.v1.team_example.worker-host-1.svc.team", "_INBOX.worker-host-1"),
    ("ua.v1.team_example.worker-host-1.svc.team", "_INBOX.worker-host-1.*"),
    ("ua.v1.team_example.worker-host-1.svc.team", "_INBOX.worker-host-1.>"),
    ("ua.v1.team_example.worker-host-1.svc.team", "_INBOX.worker-host-1..abc"),
    ("ua.v1.team_example.worker-host-1.svc.team", "_INBOX.worker-host-1.a b"),
    # No reply subject, a subject outside protocol 1, and a peer installation's slot.
    ("ua.v1.team_example.worker-host-1.svc.team", None),
    ("ua.v1.team_example.worker-host-1.svc.team", ""),
    ("other.v1.team_example.worker-host-1.svc.team", "_INBOX.worker-host-1.abc"),
    ("ua.v1.team_example.worker-host-1", "_INBOX.worker-host-1.abc"),
    ("ua.v1.team_example.x-install_peer.svc.team", "_INBOX.x-install_peer.abc"),
])
def test_a_receiver_answers_no_other_reply_subject(request_subject: str, reply_subject: str | None) -> None:
    """README, "Answering only the requester's inbox": anything else is dropped unanswered."""

    assert wire_frame.answer_subject(request_subject, reply_subject) is None


def test_every_request_address_puts_the_sender_slot_where_answer_subject_reads_it() -> None:
    """Each request/reply address, filled for a sender, gives a subject whose own inbox answer_subject accepts."""

    addresses = TRANSPORT["classes"]["request_reply"]
    for address in [*addresses["addresses"], *addresses["installation_addresses"]]:
        filled = address.format(agent="lead", sender="worker-host-1")
        subject = (f"ua.v1.{filled}" if address.startswith(TRANSPORT["installation_scope"] + ".")
                   else f"ua.v1.team_example.worker-host-1.{filled}")
        assert wire_frame.answer_subject(subject, "_INBOX.worker-host-1.x") == "_INBOX.worker-host-1.x", address
        assert wire_frame.answer_subject(subject, "_INBOX.another-host.x") is None, address


def test_key_value_grants_let_a_host_write_only_its_own_records() -> None:
    """README, "Key-value grants": each writer's keys are filled for one host, never as a wildcard of an id."""

    worker = expanded("worker_host", partition=[3], pool=["researcher"])
    assert "$KV.UA1_HOSTS.worker_host-1" in worker
    # The records of the agents of its own partitions, which all run on it.
    assert "$KV.UA1_AGENTS.team_example.3.*" in worker
    assert not {subject for subject in worker if subject.startswith("$KV.")} - {
        "$KV.UA1_HOSTS.worker_host-1", "$KV.UA1_AGENTS.team_example.3.*"}
    services = expanded("team_services")
    assert {"$KV.UA1_PLACEMENT.team_example.*", "$KV.UA1_CERTS.session.install_example.team_example.*",
            "$KV.UA1_LOCKS.team_services.team_example", "$KV.UA1_BLOCK_LIST_team_example.team_example",
            "$KV.UA1_TEAM_VIEW_team_example.team_example.>"} <= services
    assert not {subject for subject in services if subject.startswith("$KV.UA1_CERTS.") and "install_peer" in subject}
    # The authority writes its own installation's trust records; the edge adapter only peers' copies.
    authority = {subject for subject in expanded("installation_authority") if subject.startswith("$KV.UA1_CERTS.")}
    assert authority == {"$KV.UA1_CERTS.host.install_example.>", "$KV.UA1_CERTS.revocations.install_example",
                         "$KV.UA1_CERTS.agreement.*", "$KV.UA1_CERTS.team_link.*.*"}
    edge = {subject for subject in expanded("edge_adapter") if subject.startswith("$KV.UA1_CERTS.")}
    assert edge == {"$KV.UA1_CERTS.host.install_peer.>", "$KV.UA1_CERTS.revocations.install_peer",
                    "$KV.UA1_CERTS.session.install_peer.>"}
    alone = HostPlacement("edge-adapter-1", ("team_example",), installation="install_example")
    assert not {subject for subject in expanded("edge_adapter", alone) if subject.startswith("$KV.UA1_CERTS.")}
    # Only the team services take the single-instance lock, and only they place agents.
    for role in REGISTRY["host_roles"]:
        publish = role_permissions(role)["publish"]
        assert any(subject.startswith("$KV.UA1_LOCKS.") for subject in publish) == (role == "team_services"), role
        assert any(subject.startswith("$KV.UA1_PLACEMENT.") for subject in publish) == (role == "team_services"), role
    # Every role that may store a record has a key template for it.
    for name, record in REGISTRY["state_records"].items():
        assert set(record["writers"]) <= set(TRANSPORT["key_value"][record["bucket"]]["writers"]), name


def test_no_bucket_reader_changes_or_deletes_another_hosts_watch() -> None:
    """README, "Key-value grants": a reader creates only unnamed consumers and deletes none; the owner cleans up."""

    for role in REGISTRY["host_roles"]:
        publish = role_permissions(role)["publish"]
        creates = {subject for subject in publish if subject.startswith(("$JS.API.CONSUMER.CREATE.KV_",
                                                                         "$JS.API.CONSUMER.DURABLE.CREATE.KV_"))}
        # The unnamed create: no consumer name in the subject, so no durable and no existing consumer.
        assert creates == {f"$JS.API.CONSUMER.CREATE.KV_{bucket}" for bucket, spec in TRANSPORT["key_value"].items()
                           if role in spec["readers"]}, role
        deletes = {subject for subject in publish if subject.startswith("$JS.API.CONSUMER.DELETE.")}
        # Only the topology owner deletes consumers, on every stream of the account.
        assert deletes == ({"$JS.API.CONSUMER.DELETE.*.*"} if role == TRANSPORT["topology_owner"] else set()), role
        # Readers read through direct gets; no reader reads a bucket's stream by sequence.
        assert not {subject for subject in publish if subject.startswith("$JS.API.STREAM.MSG.GET.KV_")}, role


def test_a_host_reads_only_its_own_teams_bucket_of_peoples_words() -> None:
    """README, "One bucket per team for people's words": a host of team_a gets no grant on team_b's team view or block list."""

    per_team = [bucket for bucket in TRANSPORT["key_value"] if "{team}" in bucket]
    assert sorted(per_team) == ["UA1_BLOCK_LIST_{team}", "UA1_TEAM_VIEW_{team}"]
    for role in ("gateway", "lead_host", "worker_host", "team_services"):
        subjects = expanded(role, HostPlacement(f"{role}-1", ("team_a",), installation="install_example"))
        assert {subject for subject in subjects if "KV_UA1_TEAM_VIEW_team_a" in subject}, role
        assert not {subject for subject in subjects if "team_b" in subject}, role
    for name in ("team_view", "block_list"):
        spec = kinds.STATE_RECORDS[name]
        assert spec.bucket_for("team_a") == spec.bucket.replace("{team}", "team_a") != spec.bucket
    assert kinds.STATE_RECORDS["host"].bucket_for("team_a") == "UA1_HOSTS"


def test_a_buckets_stream_refuses_rollups_and_serves_direct_reads() -> None:
    """README, "Every bucket's stream settings": the topology owner creates each bucket as a stream with these settings."""

    from custom_messages.wire.buckets import bucket_stream

    hosts = bucket_stream(TRANSPORT, "UA1_HOSTS")
    assert hosts == {"name": "KV_UA1_HOSTS", "subjects": ["$KV.UA1_HOSTS.>"], "max_msgs_per_subject": 1,
                     "allow_rollup_hdrs": False, "deny_delete": True, "deny_purge": True, "allow_direct": True,
                     "storage": "file", "max_consumers": TRANSPORT["key_value_stream"]["max_consumers"],
                     "max_age": TRANSPORT["key_value"]["UA1_HOSTS"]["per_key_ttl_seconds"]}
    view = bucket_stream(TRANSPORT, "UA1_TEAM_VIEW_{team}", "team_a")
    assert (view["name"], view["subjects"], "max_age" in view) == ("KV_UA1_TEAM_VIEW_team_a", ["$KV.UA1_TEAM_VIEW_team_a.>"], False)
    with pytest.raises(ValueError, match="once per team"):
        bucket_stream(TRANSPORT, "UA1_TEAM_VIEW_{team}")


@pytest.mark.parametrize(("change", "problem"), [
    (lambda t: t["key_value"]["UA1_CERTS"]["writers"].pop("team_services"), "have no key template"),
    (lambda t: t["key_value"]["UA1_HOSTS"]["writers"].update(worker_host=["{pool}"]), "uses only"),
    (lambda t: t["key_value"]["UA1_HOSTS"]["readers"].append("nobody"), "readers are distinct host roles"),
    (lambda t: t["key_value"]["UA1_LOCKS"].pop("readers"), "fields are"),
    (lambda t: t["key_value_stream"].update(allow_rollup_hdrs=True), "allow_rollup_hdrs is False"),
    (lambda t: t["key_value_stream"].update(deny_purge=False), "deny_purge is True"),
    (lambda t: t["key_value_stream"].update(history=5), "history is 1"),
    (lambda t: t["key_value_stream"].update(max_consumers=0), "max_consumers is a positive"),
    (lambda t: t["key_value_stream"].pop("allow_direct"), "fields are"),
    (lambda t: t["key_value"].update({"UA1_X_{agent}": t["key_value"].pop("UA1_LOCKS")}), "only {team}"),
    (lambda t: t["key_value"]["UA1_AGENTS"]["writers"].update(worker_host=[">"]), "starts with a fixed word"),
    (lambda t: t["key_value"]["UA1_HOSTS"]["writers"].update(worker_host=["*"]), "starts with a fixed word"),
    (lambda t: t["key_value"]["UA1_CERTS"]["writers"].update(edge_adapter=["host.>.x"]), "ends with >"),
    (lambda t: t["dead_letter_custody"].update(streams=["UA1_EDGE_WORK_{team}"]), "dead_letter class's streams"),
    (lambda t: t["streams"]["UA1_DLQ_{team}"].pop("max_msgs_per_subject"), "one message per subject"),
])
def test_the_generator_refuses_buckets_and_custody_it_cannot_grant(change, problem: str) -> None:
    transport = copy.deepcopy(TRANSPORT)
    change(transport)
    with pytest.raises(EXPORT.ContractError, match=problem):
        EXPORT.check_stream_management(EXPORT.load_yaml("registry.yaml"), transport)


def test_blob_grants_follow_who_receives_writes_and_deletes_blobs() -> None:
    """README, "Blobs": readers are exactly the roles that receive a blob reference; only the team services delete."""

    blobs = TRANSPORT["object_store"]["UA1_BLOBS"]
    receivers = EXPORT.blob_receivers(REGISTRY, TRANSPORT, loaded_schemas())
    assert set(blobs["readers"]) == receivers == {"gateway", "lead_host", "worker_host", "team_services", "edge_adapter"}
    assert set(blobs["writers"]) == {"gateway", "lead_host", "worker_host", "team_services"}
    assert blobs["deleters"] == ["team_services"]
    reads = {"$JS.API.STREAM.INFO.OBJ_UA1_BLOBS", "$JS.API.STREAM.MSG.GET.OBJ_UA1_BLOBS"}
    writes = {"$O.UA1_BLOBS.C.>", "$O.UA1_BLOBS.M.>"}
    for role in REGISTRY["host_roles"]:
        publish = set(role_permissions(role)["publish"])
        # All of the read grants or none; the topology owner also reads the stream's information.
        assert (reads <= publish) == (role in receivers), role
        assert not (reads - publish) or not (reads & publish - {"$JS.API.STREAM.INFO.OBJ_UA1_BLOBS"}), role
        assert (writes & publish) == (writes if role in blobs["writers"] else set()), role
        assert ("$JS.API.STREAM.PURGE.OBJ_UA1_BLOBS" in publish) == (role == "team_services"), role
        # S2: readers read chunks via STREAM.MSG.GET next_by_subj, never by creating consumers on OBJ_UA1_BLOBS.
        assert not {subject for subject in publish if subject.startswith((
            "$JS.API.CONSUMER.CREATE.OBJ_", "$JS.API.CONSUMER.DURABLE.CREATE.OBJ_",
            "$JS.API.CONSUMER.INFO.OBJ_", "$JS.FC.OBJ_",
        ))}, role
        # Only the topology owner creates the bucket's stream (any stream of the account).
        assert not {subject for subject in publish if subject.startswith("$JS.API.STREAM.CREATE.")} - (
            {"$JS.API.STREAM.CREATE.*"} if role == TRANSPORT["topology_owner"] else set()), role
        assert ("$JS.API.STREAM.CREATE.*" in publish) == (role == TRANSPORT["topology_owner"]), role
    # Each team's copies are its own; rollups are off so no writer can erase the bucket; S4 bounds consumers and bytes.
    assert blobs["object_name"] == "{team}~{sha256}"
    assert blobs["size_kind"] == "blobs"
    assert TRANSPORT["object_store_stream"]["allow_rollup_hdrs"] is False
    assert TRANSPORT["object_store_stream"]["discard"] == "new"
    assert TRANSPORT["object_store_stream"]["max_consumers"] == 64
    assert not any("$JS.API.STREAM.NAMES" in subject for role in REGISTRY["host_roles"]
                   for subject in role_permissions(role)["publish"])
    # The headers name the owner, the team, the person by reference and the digest, each of a shared type.
    assert {name: header["value"] for name, header in blobs["headers"].items()} == {
        "UA-Blob-SHA256": "sha256_digest", "UA-Blob-Team": "team_id", "UA-Blob-Request": "record_id",
        "UA-Blob-Agent": "agent_id", "UA-Blob-Person": "person_ref"}
    readme = (CONTRACT / "README.md").read_text(encoding="utf-8")
    assert all(f"`{name}`" in readme for name in blobs["headers"])
    assert "Not generated yet" not in readme


def test_the_readme_metadata_example_follows_the_nats_object_store_format() -> None:
    """The README's metadata example is what writers write and readers read (README, "Blobs").

    Writers, readers and the Rust peers build the metadata from this example, so its
    subject, padded digest, chunk count and owner headers must agree with the contract.
    """

    blobs = TRANSPORT["object_store"]["UA1_BLOBS"]
    readme = (CONTRACT / "README.md").read_text(encoding="utf-8")
    section = readme[readme.index("A metadata message for 300,000 bytes"):]
    subject = re.search(r"`(\$O\.UA1_BLOBS\.M\.[^`]+)`", section).group(1)
    info = json.loads(section[section.index("```json") + len("```json"):section.index("```", section.index("```json") + 7)])
    assert set(info) == {"name", "bucket", "nuid", "size", "chunks", "digest", "headers", "options"}
    assert info["bucket"] == "UA1_BLOBS" and info["options"] == {"max_chunk_size": blobs["chunk_bytes"]}
    # NATS spells the metadata subject's name and the digest in padded base64url.
    assert subject == "$O.UA1_BLOBS.M." + base64.urlsafe_b64encode(info["name"].encode()).decode()
    assert subject.endswith("=")
    team, digest = info["name"].split("~")
    assert info["digest"] == "SHA-256=" + digest + "="
    assert info["chunks"] == -(-info["size"] // blobs["chunk_bytes"])
    shared = json.loads((CONTRACT / "schemas" / "common.schema.json").read_text(encoding="utf-8"))["$defs"]
    assert set(info["headers"]) <= set(blobs["headers"])
    for name, values in info["headers"].items():
        assert len(values) == 1 and re.fullmatch(shared[blobs["headers"][name]["value"]]["pattern"], values[0]), name
    assert info["headers"]["UA-Blob-SHA256"] == [digest] and info["headers"]["UA-Blob-Team"] == [team]
    assert sum(blobs["headers"][name]["presence"] == "owner" for name in info["headers"]) == 1


@pytest.mark.parametrize(("change", "problem"), [
    (lambda t: t["object_store"]["UA1_BLOBS"]["readers"].remove("edge_adapter"), "readers are exactly the roles"),
    (lambda t: t["object_store"]["UA1_BLOBS"]["readers"].append("scheduler"), "readers are exactly the roles"),
    (lambda t: t["object_store"]["UA1_BLOBS"]["readers"].append("gateway"), "distinct host roles"),
    (lambda t: t["object_store"]["UA1_BLOBS"]["writers"].append("edge_adapter"), None),  # a reader may also write
    (lambda t: t["object_store"]["UA1_BLOBS"]["writers"].append("scheduler"), "writers also read"),
    (lambda t: t["object_store"]["UA1_BLOBS"]["deleters"].append("edge_adapter"), "deleters also write"),
    (lambda t: t["object_store"]["UA1_BLOBS"]["deleters"].clear(), "deleters are distinct host roles"),
    (lambda t: t["object_store"]["UA1_BLOBS"].update(object_name="{sha256}"), "object_name is"),  # no team
    (lambda t: t["object_store"]["UA1_BLOBS"].update(object_name="{team}~{digest}"), "object_name is"),
    (lambda t: t["object_store"]["UA1_BLOBS"].update(object_name="{sha256}~{team}"), "object_name is"),
    (lambda t: t["object_store"]["UA1_BLOBS"].update(object_name="{team}{sha256}"), "object_name is"),
    (lambda t: t["object_store"]["UA1_BLOBS"].update(object_name="{team}~sha256"), "object_name is"),
    (lambda t: t["object_store"]["UA1_BLOBS"].update(object_name="{team}~{name}"), "patterns without '~'"),
    (lambda t: t["object_store"]["UA1_BLOBS"]["headers"]["UA-Blob-Team"].update(value="team"), "names a common.schema.json type"),
    (lambda t: t["object_store"]["UA1_BLOBS"]["headers"]["UA-Blob-Team"].update(presence="sometimes"), "when it is present"),
    (lambda t: t["object_store"]["UA1_BLOBS"]["headers"].update({"X-Owner": {"value": "agent_id", "presence": "owner"}}),
     "UA-Blob- followed by words"),
    (lambda t: t["object_store"]["UA1_BLOBS"]["headers"].pop("UA-Blob-Agent"), "at least two kinds of owner"),
    (lambda t: t["object_store"].update({"UA1_BLOBS_{team}": t["object_store"].pop("UA1_BLOBS")}), "installation-wide"),
    (lambda t: t["object_store"]["UA1_BLOBS"].update(chunk_bytes=0), "chunk_bytes is"),
    (lambda t: t["object_store"]["UA1_BLOBS"].update(chunk_bytes=t["limits"]["nats_max_payload_bytes"] + 1), "chunk_bytes is"),
    (lambda t: t["object_store"]["UA1_BLOBS"].update(chunk_bytes=131072.0), "chunk_bytes is"),
    (lambda t: t["object_store"]["UA1_BLOBS"].update(orphan_chunk_grace_seconds=2 * t["clock_skew_seconds"]),
     "orphan_chunk_grace_seconds is"),
    (lambda t: t["object_store"]["UA1_BLOBS"].pop("orphan_chunk_grace_seconds"), "installation-wide"),
    (lambda t: t["object_store_stream"].update(deny_purge=True), "deny_purge is False"),
    # With rollups allowed, any writer could erase every object with Nats-Rollup: all.
    (lambda t: t["object_store_stream"].update(allow_rollup_hdrs=True), "allow_rollup_hdrs is False"),
    (lambda t: t["object_store_stream"].update(storage="disk"), "storage is file or memory"),
    (lambda t: t["object_store_stream"].update(discard="old"), "discard is new"),
    (lambda t: t["object_store_stream"].update(max_consumers=0), "max_consumers is a positive"),
    (lambda t: t["object_store_stream"].pop("max_consumers"), "fields are"),
    (lambda t: t["object_store_stream"].pop("deny_delete"), "fields are"),
    (lambda t: t["object_store"]["UA1_BLOBS"].update(size_kind="unknown"), "size_kind is one of"),
    (lambda t: t["object_store"]["UA1_BLOBS"].pop("size_kind"), "installation-wide"),
])
def test_the_generator_refuses_blob_grants_it_cannot_justify(change, problem: str | None) -> None:
    transport = copy.deepcopy(TRANSPORT)
    change(transport)
    check = lambda: EXPORT.check_object_store(REGISTRY, transport, loaded_schemas())  # noqa: E731
    if problem is None:
        check()
        return
    with pytest.raises(EXPORT.ContractError, match=problem):
        check()


def test_a_kind_that_starts_carrying_a_blob_needs_its_receivers_to_read() -> None:
    """A role that would receive a blob reference without the read grant is refused, through the schema, not a list."""

    schemas = copy.deepcopy(loaded_schemas())
    registry = copy.deepcopy(REGISTRY)
    # The scheduler receives no blob today; give one kind it receives a blob reference.
    kind = next(name for name, entry in registry["kinds"].items()
                if "scheduler" in entry["receivers"] and not EXPORT.reaches_blob(
                    EXPORT.ModelWriter(schemas), entry["body"], schemas[entry["body"]], set()))
    file = registry["kinds"][kind]["body"]
    common = Path("common.schema.json").relative_to(Path(file).parent, walk_up=True).as_posix()
    schemas[file].setdefault("properties", {})["attachment"] = {"$ref": f"{common}#/$defs/blob_ref"}
    assert "scheduler" in EXPORT.blob_receivers(registry, TRANSPORT, schemas)
    with pytest.raises(EXPORT.ContractError, match="readers are exactly the roles"):
        EXPORT.check_object_store(registry, TRANSPORT, schemas)


def test_blob_index_operations_match_their_senders_authority_and_models() -> None:
    """CR-3, A4 and C06: blobs.register and unified team.delete_person_data live on svc.team with generated wire models."""

    register = REGISTRY["kinds"]["blobs.register"]
    assert register["address"] == "svc.team"
    assert set(register["senders"]) == {"gateway", "lead_host", "worker_host"}
    assert register["receivers"] == ["team_services"]
    assert register["authority"] == "none"
    assert register["idempotency"] == ["/issuer/runtime", "/body/request_id"]
    assert set(register["reply"]["errors"]) == {"not_allowed", "runtime_error"}

    assert "blobs.delete_person" not in REGISTRY["kinds"]
    assert "blobs.delete_person" not in kinds.KINDS

    delete_person = REGISTRY["kinds"]["team.delete_person_data"]
    assert delete_person["address"] == "svc.team"
    assert set(delete_person["senders"]) == {"gateway"}
    assert delete_person["receivers"] == ["team_services"]
    assert delete_person["authority"] == "required"
    assert delete_person["authority_binding"] == {
        "type": "command", "at": "/body/request_id",
    }
    assert delete_person["idempotency"] == ["/issuer/runtime", "/body/request_id"]
    assert set(delete_person["reply"]["errors"]) == {"retry_later", "not_allowed", "runtime_error"}

    assert kinds.KINDS["blobs.register"].body_model is models.BlobsRegisterBodyAdapter
    assert kinds.KINDS["blobs.register"].reply_model is models.BlobsRegisterReplyAdapter
    assert kinds.KINDS["team.delete_person_data"].body_model is models.TeamDeletePersonDataBodyAdapter
    assert kinds.KINDS["team.delete_person_data"].reply_model is models.TeamDeletePersonDataReplyAdapter
    retry_reply = models.TeamDeletePersonDataReplyAdapter.validate_python({
        "outcome": "retry_later",
        "owners_removed": 1,
        "blobs_deleted": 1,
        "blobs_kept": 0,
        "dlq_copies_deleted": 5,
        "dlq_copies_kept": 20,
    })
    assert retry_reply.outcome == "retry_later" and retry_reply.dlq_copies_deleted == 5


def test_only_the_team_services_read_their_teams_dead_letters() -> None:
    """README, "Dead letters": notices wait in their team's stream, read through the team services' consumer."""

    consumer = TRANSPORT["consumers"]["dead_letters"]
    assert (consumer["stream"], consumer["name"]) == ("UA1_DLQ_{team}", "dlq~{team}")
    for role in REGISTRY["host_roles"]:
        reads = [subject for subject in role_permissions(role)["publish"] if "UA1_DLQ" in subject]
        if role == "team_services":
            assert set(reads) == {"$JS.API.CONSUMER.INFO.UA1_DLQ_{team}.dlq~{team}",
                                  "$JS.API.CONSUMER.MSG.NEXT.UA1_DLQ_{team}.dlq~{team}", "$JS.ACK.UA1_DLQ_{team}.dlq~{team}.>",
                                  "$JS.API.STREAM.INFO.UA1_DLQ_{team}",
                                  "$JS.API.STREAM.MSG.GET.UA1_DLQ_{team}", "$JS.API.STREAM.MSG.DELETE.UA1_DLQ_{team}",
                                  "$JS.API.CONSUMER.INFO.UA1_DLQ_ADVISORY_{team}.adv_team~{team}",
                                  "$JS.API.CONSUMER.MSG.NEXT.UA1_DLQ_ADVISORY_{team}.adv_team~{team}",
                                  "$JS.ACK.UA1_DLQ_ADVISORY_{team}.adv_team~{team}.>"}
        elif role == TRANSPORT["topology_owner"]:
            # Its grants name every stream of the account, this one included, which is how it could read
            # the copies (README, "Dead letters"); none names this stream.
            assert not reads and EXPORT.TOPOLOGY_OWNER_GRANTS <= set(role_permissions(role)["publish"])
        else:
            assert not reads, (role, reads)


def test_the_team_services_lock_names_its_holders_process() -> None:
    """README, "The team services' lock": the runtime alone cannot tell two processes of one runtime apart."""

    lock = validator("team-services-lock.schema.json")
    held = {"runtime": "team-services-1", "instance": "3f9c0a7d5e21b846", "lease_ends_at": "2026-10-22T04:30:30.000Z"}
    assert not list(lock.iter_errors(held))
    for broken in ({key: value for key, value in held.items() if key != "instance"}, {**held, "instance": "short"},
                   {**held, "instance": "3F9C0A7D5E21B846"}, {**held, "holder": "team-services-1"}):
        assert list(lock.iter_errors(broken)), broken
    assert "team-services-lock.schema.json" in TRANSPORT["key_value"]["UA1_LOCKS"]["description"]


def test_a_session_from_a_reply_is_kept_and_lets_its_host_sign_for_the_agent() -> None:
    """README, "Agent sessions": the host keeps the session it was given, then signs frames for the agent."""

    reply = fixtures.example_frame("sessions.open.reply", "ok")
    store = fixtures.trust_store()
    verified = fixtures.verify(json.dumps(reply).encode(), reply, trust=store)
    assert verified.frame.audience.target == "host"
    # Before it keeps the session, the host cannot sign for the agent.
    unplaced = deepcopy(fixtures.example_frame("schedules.get", "agent"))
    unplaced["issuer"].update(agent="researcher-3", session="s-researcher-3-1")
    with pytest.raises(FrameRefused) as refused:
        fixtures.verify(fixtures.resign(unplaced), unplaced, trust=store)
    assert refused.value.code == "wrong_issuer"
    assert store.add(json.dumps(reply["body"]["session"]).encode(), now=fixtures.NOW)
    status = deepcopy(fixtures.example_frame("schedules.get", "agent"))
    status["issuer"].update(agent="researcher-3", session="s-researcher-3-1")
    status["issued_at"], status["expires_at"] = "2026-10-22T04:30:00.500Z", "2026-10-22T04:30:30.000Z"
    fixtures.verify(fixtures.resign(status), status, trust=store)


def test_the_scheduler_answers_only_run_context_sign_and_reads_no_copies() -> None:
    """Only a scheduler signs a run's token (README, "A run's token"); it listens at its own address, never at svc.team."""

    scheduler = role_permissions("scheduler")
    assert scheduler["subscribe"] == ["_INBOX.{self}.>", "ua.v1.{team}.*.svc.scheduler"]
    # It reads the buckets and writes only its own liveness record; it reads no queue.
    buckets = EXPORT.key_value_grants(TRANSPORT)["scheduler"]
    assert [subject for subject in scheduler["publish"] if subject.startswith(("$JS.", "$KV."))] == sorted(buckets)
    assert [subject for subject in buckets if subject.startswith("$KV.")] == ["$KV.UA1_HOSTS.{self}"]
    assert "ua.v1.{team}.*.svc.scheduler" not in role_permissions("team_services")["subscribe"]
    assert [kind for kind, spec in kinds.KINDS.items() if "svc.scheduler" in spec.addresses.values()] == ["run_context.sign"]


def carried_tokens(value, at: str):
    """The authority tokens a body carries, with their JSON pointers."""

    if isinstance(value, dict):
        if {"token_id", "bound_to", "signature"} <= set(value):
            yield at, value
        for name, item in value.items():
            yield from carried_tokens(item, f"{at}/{name}")
    elif isinstance(value, list):
        for index, item in enumerate(value):
            yield from carried_tokens(item, f"{at}/{index}")


def test_every_token_an_example_body_carries_verifies() -> None:
    """A token in a body (the scheduler's run token) passes the receivers' own checks of a token.

    Its signer's certificate and role, the person or schedule it names, its signature
    and its lifetime, at the time the frame carrying it was issued.
    """

    trust = fixtures.trust_store()
    checked = []
    for path in valid_examples():
        frame = json.loads(path.read_text(encoding="utf-8"))
        for at, token in carried_tokens(frame["body"], "/body"):
            verified = wire_frame.verify_authority_token(models.AuthorityToken.model_validate(token), token, trust,
                                                         valid_at=parse_timestamp(frame["issued_at"]), now=fixtures.NOW,
                                                         at=at)
            checked.append((path.parent.name, verified.certificate.runtime))
    assert ("run_context.sign.reply", "scheduler-1") in checked, checked


def test_a_token_is_valid_when_the_frame_is_received_within_the_clock_tolerance() -> None:
    """README, "On behalf of a person": without a stored time, a frame's token must still be valid by the receiver's clock."""

    frame = fixtures.example_frame("access.resolved", "full")
    data = json.dumps(frame).encode()
    token_end = parse_timestamp(frame["authority"]["expires_at"])
    assert parse_timestamp(frame["issued_at"]) < token_end
    fixtures.verify(data, frame, {"now": format_timestamp(token_end + SKEW - timedelta(milliseconds=1))})
    refused = refusal(data, frame, {"now": format_timestamp(token_end + SKEW)})
    assert (refused.code, refused.at) == ("bad_authority", "/authority/expires_at")


def test_queued_works_token_is_judged_when_the_stream_stored_it() -> None:
    """A person's decision that waits in the queue past its token's end is accepted; one stored after the end is not.

    The stream's timestamp is set by the server, so a sender cannot date a frame back to
    use a token that had already expired. A request is still judged on arrival.
    """

    frame = fixtures.example_frame("access.resolved", "full")
    data = json.dumps(frame).encode()
    token_end = parse_timestamp(frame["authority"]["expires_at"])
    later = format_timestamp(token_end + timedelta(hours=1))  # still within the example revocations record
    fixtures.verify(data, frame, {"now": later, "stored_at": format_timestamp(token_end + SKEW - timedelta(milliseconds=1))})
    refused = refusal(data, frame, {"now": later, "stored_at": format_timestamp(token_end + SKEW)})
    assert (refused.code, refused.at) == ("bad_authority", "/authority/expires_at")
    # A request is no queued work: a stored time, even one after its token's end, does not count.
    command = fixtures.example_frame("tasks.cancel", "by-all")
    command_end = parse_timestamp(command["authority"]["expires_at"])
    fixtures.verify(json.dumps(command).encode(), command, {"stored_at": format_timestamp(command_end + timedelta(hours=1))})
    with pytest.raises(ValueError, match="time zone"):
        wire_frame.verify_frame(data, trust=fixtures.trust_store(), receiver=fixtures.default_receiver(frame),
                                arrived_on=frame["subject"], now=fixtures.NOW, replay=fixtures.replay_holding(),
                                stored_at=fixtures.NOW.replace(tzinfo=None))


def test_a_corrected_decision_is_a_new_message_and_a_retried_one_is_not() -> None:
    """README, "Change reviews", step 3: each decision has its own id, which its key names."""

    decision = fixtures.example_frame("access.resolved", "use-change")
    corrected = copy.deepcopy(decision)
    corrected["body"]["decision_id"] = "decision_5"
    assert registry_key(decision) == registry_key(copy.deepcopy(decision))
    assert registry_key(corrected) != registry_key(decision)
    without = copy.deepcopy(decision)
    del without["body"]["decision_id"]
    assert not validator("bodies/access.resolved.schema.json").is_valid(without["body"])


def test_a_change_review_answers_with_the_version_and_refuses_another_requests_case() -> None:
    """README, "Change reviews", steps 1, 4 and 6."""

    decided = fixtures.example_frame("access.decision", "change-decided")["body"]["status"]
    assert (decided["choice"], decided["seen_version"]) == ("use_change", "3")
    schema = json.loads((CONTRACT / "schemas/bodies/access.decision.schema.json").read_text())
    refused = next(alternative for alternative in schema["properties"]["status"]["oneOf"]
                   if alternative["properties"]["state"]["const"] == "refused")
    assert "not_own_case" in refused["properties"]["code"]["enum"]
    withdrawn = fixtures.example_frame("access.resolved", "withdrawn-by-message")
    fixtures.verify(json.dumps(withdrawn).encode(), withdrawn)
    assert withdrawn["body"]["choice"] == "withdrawn_by_message"


def test_the_edge_adapter_neither_presents_nor_receives_a_persons_token() -> None:
    """README, "On behalf of a person": outside agents never hold a person's token, in either direction."""

    answer = fixtures.example_frame("task.answer", "from-outside-agent")
    answer["authority"] = fixtures.example_frame("custody.confirmed", "claim-with-token")["authority"]
    refused = refusal(fixtures.resign(answer), answer)
    assert (refused.code, refused.at) == ("bad_authority", "/authority/bound_to/type")
    for kind, entry in REGISTRY["kinds"].items():
        if "edge_adapter" in entry["senders"] and entry.get("authority", "none") != "none":
            bindings = entry["authority_binding"] if isinstance(entry["authority_binding"], list) else [entry["authority_binding"]]
            assert all("edge_adapter" not in binding.get("senders", entry["senders"]) for binding in bindings), kind
    registry = copy.deepcopy(EXPORT.load_yaml("registry.yaml"))
    registry["kinds"]["task.answer"]["authority_binding"] = {"type": "root_task"}
    with pytest.raises(EXPORT.ContractError, match="presents no token"):
        EXPORT.check_registry(registry, TRANSPORT, EXPORT.load_yaml("team-topologies.yaml"), loaded_schemas())


def test_a_move_and_the_confirmations_share_one_numbering_per_task() -> None:
    """README, "After a move" and "Claims": two claimants that lost are told apart, and an older confirmation is ignored."""

    assert REGISTRY["kinds"]["custody.moved"]["idempotency"] == ["/body/task_id", "/body/sequence"]
    moved = fixtures.example_frame("custody.moved", "claimed-elsewhere")
    claim = fixtures.example_frame("custody.confirmed", "claim-with-token")
    assert (moved["body"]["task_id"], moved["body"]["custody_token"]) == (claim["body"]["task_id"], claim["body"]["custody_token"])
    assert moved["body"]["sequence"] > claim["body"]["sequence"] and moved["body"]["reason"] == "claimed_elsewhere"


def test_tasks_for_a_worker_pool_carry_no_token_and_their_copies_do() -> None:
    """The holder of pool work receives the task's token from the team services, in custody.confirmed."""

    assert kinds.KINDS["task.request"].authority_by_target == {"pool": "none"}
    for path in (EXAMPLES / "valid" / "task.request").glob("*.json"):
        frame = json.loads(path.read_text(encoding="utf-8"))
        if frame["audience"]["target"] == "pool":
            assert "authority" not in frame, path.name
    copy_frame = fixtures.example_frame("task.request", "scheduled-run-copy-to-team-services")
    original = fixtures.example_frame("task.request", "scheduled-run")
    confirmed = fixtures.example_frame("custody.confirmed", "claim-with-token")
    assert copy_frame["authority"] == confirmed["authority"]
    assert copy_frame["causation_id"] == original["message_id"]
    assert confirmed["body"]["task_id"] == original["body"]["task_id"]


@pytest.mark.parametrize(("narrower", "problem"), [
    ({"work.pool.{pool}": "required"}, "narrows the authority"),
    ({"work.team": "none"}, "narrows the authority"),
    ({"work.pool.{pool}": "sometimes"}, "narrows the authority"),
    (["work.pool.{pool}"], "maps some of its own addresses"),
])
def test_authority_by_address_only_narrows_a_kinds_own_addresses(narrower, problem: str) -> None:
    registry = copy.deepcopy(EXPORT.load_yaml("registry.yaml"))
    registry["kinds"]["task.request"]["authority_by_address"] = narrower
    with pytest.raises(EXPORT.ContractError, match=problem):
        EXPORT.check_registry(registry, TRANSPORT, EXPORT.load_yaml("team-topologies.yaml"), CONTRACT_SCHEMAS)


def test_a_run_token_names_no_person_exactly_when_the_run_is_system_work() -> None:
    answers = [json.loads(path.read_text(encoding="utf-8"))["body"]
               for path in (EXAMPLES / "valid" / "run_context.sign.reply").glob("*.json")]
    signed = [body for body in answers if body["outcome"] == "ok"]
    assert {body["system_work"] for body in signed} == {True, False}
    assert all(body["system_work"] == ("person" not in body["authority"]) for body in signed)


def test_each_example_command_has_its_own_token() -> None:
    """README, "On behalf of a person": a command token is bound to one command; only the team services' relay carries it again."""

    uses: dict[str, list] = {}
    for path in valid_examples():
        frame = json.loads(path.read_text(encoding="utf-8"))
        token = frame.get("authority")
        if token is not None and token["bound_to"]["type"] == "command":
            uses.setdefault(token["token_id"], []).append((frame["kind"], token))
    assert uses
    for token_id, carried in uses.items():
        assert all(use == carried[0] for use in carried), token_id


def test_every_reply_example_names_exactly_one_request() -> None:
    """A reply example finds its request by message id, so no other example may share that id."""

    frames = [json.loads(path.read_text(encoding="utf-8")) for path in valid_examples()]
    ids = [frame["message_id"] for frame in frames]
    shared = sorted({frame["causation_id"] for frame in frames if "causation_id" in frame and ids.count(frame["causation_id"]) != 1})
    assert not shared, shared


def test_every_kind_has_an_invalid_example() -> None:
    """README, "Examples": every kind has a valid example and an invalid one."""

    refused = set()
    for path in invalid_examples():
        case = json.loads(path.read_text(encoding="utf-8"))
        refused.add(json.loads((EXAMPLES / "valid" / case["base"]).read_text(encoding="utf-8"))["kind"])
    assert set(REGISTRY["kinds"]) <= refused, sorted(set(REGISTRY["kinds"]) - refused)


RESOLVER = EXPORT.ModelWriter(loaded_schemas())


def variant_values(file: str, node: dict, path: str, found: dict, depth: int = 0) -> None:
    """Each oneOf in a body schema: its JSON path and the constant that names each alternative."""

    while "$ref" in node:
        file, fragment = RESOLVER.resolve(file, node["$ref"])
        node = RESOLVER.node(file, fragment)
        if (file, fragment) == ("common.schema.json", "/$defs/authority_token"):
            # A carried token's bindings are covered where tokens travel, in frames' own
            # authority; anything else in it that has alternatives still needs examples here.
            node = {**node, "properties": {name: child for name, child in node["properties"].items()
                                           if name != "bound_to"}}
    if depth > 32:
        raise AssertionError(f"{file}{path}: schema nesting exceeds the frame limit; example coverage cannot skip it")
    if "oneOf" in node:
        key = EXPORT.discriminator(file, "", node, resolver=RESOLVER)
        resolved = EXPORT.alternatives(RESOLVER, file, node)
        found.setdefault(f"{path}.{key}", set()).update(variant["properties"][key]["const"] for _vf, variant in resolved)
        for vfile, variant in resolved:
            variant_values(vfile, variant, path, found, depth + 1)
    if node.get("type") == "array":
        variant_values(file, node["items"], path + "[]", found, depth + 1)
    for name, child in node.get("properties", {}).items():
        variant_values(file, child, f"{path}.{name}", found, depth + 1)


def example_values(value, path: str, wanted: dict, seen: dict) -> None:
    if isinstance(value, dict):
        for name, item in value.items():
            if f"{path}.{name}" in wanted:
                seen.setdefault(f"{path}.{name}", set()).add(item)
            example_values(item, f"{path}.{name}", wanted, seen)
    elif isinstance(value, list):
        for item in value:
            example_values(item, path + "[]", wanted, seen)


@pytest.mark.parametrize("kind", sorted([
    *REGISTRY["kinds"],
    *(f"{name}.reply" for name, entry in REGISTRY["kinds"].items() if "reply" in entry),
]))
def test_every_variant_of_a_body_has_a_valid_example(kind: str) -> None:
    """Request and reply alternatives both belong to the shared conformance corpus."""

    file = body_schema_file(kind)
    wanted: dict = {}
    variant_values(file, json.loads((CONTRACT / "schemas" / file).read_text(encoding="utf-8")), "", wanted)
    seen: dict = {}
    for path in (EXAMPLES / "valid" / kind).glob("*.json"):
        example_values(json.loads(path.read_text(encoding="utf-8"))["body"], "", wanted, seen)
    missing = {place: sorted(values - seen.get(place, set())) for place, values in wanted.items() if values - seen.get(place, set())}
    assert not missing, missing


def test_every_kind_and_reply_has_a_valid_example() -> None:
    examples = {path.parent.name for path in valid_examples()}
    expected = set(REGISTRY["kinds"]) | {f"{name}.reply" for name, entry in REGISTRY["kinds"].items() if "reply" in entry}
    assert expected <= examples, sorted(expected - examples)


# README, "Coordination between a person's requests": for these messages every fixed value and every
# true/false field appears in an example too, not only each oneOf alternative, so the other
# implementations check the same corpus. task.result counts only its coordination events.
COORDINATION_KINDS = sorted([
    *(name for name in REGISTRY["kinds"] if name.startswith("shared_work.")),
    *(f"{name}.reply" for name in REGISTRY["kinds"] if name.startswith("shared_work.")),
    "wait.ended",
    "task.result",
])


def fixed_values(file: str, node: dict, path: str, found: dict, depth: int = 0) -> None:
    """Each enum and boolean in a body schema: its JSON path and every value it may hold."""

    while "$ref" in node:
        file, fragment = RESOLVER.resolve(file, node["$ref"])
        node = RESOLVER.node(file, fragment)
    if depth > 32:
        raise AssertionError(f"{file}{path}: schema nesting exceeds the frame limit; example coverage cannot skip it")
    if "enum" in node:
        found.setdefault(path, set()).update(node["enum"])
    if node.get("type") == "boolean":
        found.setdefault(path, set()).update({True, False})
    if "oneOf" in node:
        for vfile, variant in EXPORT.alternatives(RESOLVER, file, node):
            fixed_values(vfile, variant, path, found, depth + 1)
    if node.get("type") == "array":
        fixed_values(file, node["items"], path + "[]", found, depth + 1)
    for name, child in node.get("properties", {}).items():
        fixed_values(file, child, f"{path}.{name}", found, depth + 1)


@pytest.mark.parametrize("kind", COORDINATION_KINDS)
def test_every_value_of_a_coordination_message_has_a_valid_example(kind: str) -> None:
    file = body_schema_file(kind)
    wanted: dict = {}
    fixed_values(file, json.loads((CONTRACT / "schemas" / file).read_text(encoding="utf-8")), "", wanted)
    if kind == "task.result":
        wanted = {place: values for place, values in wanted.items() if place.startswith(".coordination")}
    seen: dict = {}
    for path in (EXAMPLES / "valid" / kind).glob("*.json"):
        example_values(json.loads(path.read_text(encoding="utf-8"))["body"], "", wanted, seen)
    missing = {place: sorted(map(str, values - seen.get(place, set()))) for place, values in wanted.items()
               if values - seen.get(place, set())}
    assert not missing, missing


# README, "Schedules": where a schedule's action type travels besides schedules.install.
SCHEDULE_ACTION_PLACES = {
    "schedules.list.reply": ".schedules[].action.type",
    "schedules.get.reply": ".action.type",
    "schedules.update": ".action.type",
    "tasks.inventory.reply": ".schedules[].action.type",
}


@pytest.mark.parametrize("kind", sorted(SCHEDULE_ACTION_PLACES))
def test_schedule_action_types_match_install_and_each_has_a_valid_example(kind: str) -> None:
    install: dict = {}
    variant_values(body_schema_file("schedules.install"),
                   json.loads((CONTRACT / "schemas" / body_schema_file("schedules.install")).read_text(encoding="utf-8")),
                   "", install)
    place = SCHEDULE_ACTION_PLACES[kind]
    file = body_schema_file(kind)
    wanted: dict = {}
    fixed_values(file, json.loads((CONTRACT / "schemas" / file).read_text(encoding="utf-8")), "", wanted)
    assert wanted[place] == install[".action.type"] == {"task", "fixed_message"}
    seen: dict = {}
    for path in (EXAMPLES / "valid" / kind).glob("*.json"):
        example_values(json.loads(path.read_text(encoding="utf-8"))["body"], "", {place: wanted[place]}, seen)
    assert seen.get(place) == wanted[place], seen


def test_coordination_replies_at_their_limits_fit_in_one_frame() -> None:
    """README, "Coordination between a person's requests" ("Reply size"): the caps were chosen to fit a frame.

    With every list at its cap and every text at its longest in ASCII, a check, a refused claim,
    one page of a list and a granted wait each fit in max_frame_bytes. Longer text in other
    scripts is what the rule to leave out the oldest notes first is for.
    """

    keys = [f"file:team/{n}" + "k" * 1089 for n in range(8)]
    assert all(len(key) == 1100 for key in keys)
    rid, text, title, at = "r" * 128, "t" * 500, "T" * 200, "2026-10-22T04:30:00.000Z"
    holder = {"whose": "same_person", "root_task_id": rid, "title": title, "reason": text}
    note = {"whose": "same_person", "note_id": rid, "root_task_id": rid, "title": title, "text": text, "written_at": at}
    seen_claim = {"claim_id": rid, "resource": keys[0], "relation": "below", "ends_at": at, "holder": holder}
    own_claim = {"claim_id": rid, "resources": keys, "ends_at": at, "extensions_left": 2, "reason": text}
    wait = {"wait_id": rid, "task_id": rid, "on": {"type": "request", "root_task_id": rid, "title": title}, "ends_by": at}
    bodies = {
        "shared_work.check.reply": {"outcome": "ok", "resources": [
            {"resource": key, "can_wait": True, "claims": [seen_claim] * 8, "claims_total": 8, "notes": [note] * 8,
             "notes_total": 8} for key in keys]},
        "shared_work.claim.reply": {"outcome": "claimed", "message": text, "conflicts": [
            {"resource": key, "claims": [seen_claim] * 8, "claims_total": 8, "waiting_requests": 3} for key in keys]},
        "shared_work.list.reply": {
            "outcome": "ok",
            "this_request": {"claims": [own_claim] * 8, "claims_total": 8, "waits": [wait] * 8, "waits_total": 8},
            "requests": [{"root_task_id": rid, "title": title, "kind": "chat", "state": "running", "last_activity": text,
                          "last_activity_at": at, "claims": [own_claim] * 8, "claims_total": 8,
                          "notes": [{"note_id": rid, "resource": keys[0], "text": text, "written_at": at}] * 8,
                          "notes_total": 8}],
            "total": 64, "next_offset": 1},
        "wait.ended": {"wait_id": rid, "root_task_id": rid, "task_id": rid,
                       "ended": {"why": "claim_granted", "claim": own_claim, "notes": [note] * 8, "notes_total": 8}},
    }
    for kind, body in bodies.items():
        validator(body_schema_file(kind)).validate(body)
        frame = json.loads(next((EXAMPLES / "valid" / kind).glob("*.json")).read_text(encoding="utf-8"))
        frame["body"] = body
        size = len(json.dumps(frame, separators=(",", ":"), ensure_ascii=False).encode("utf-8"))
        assert size <= kinds.MAX_FRAME_BYTES, (kind, size)


# -- state records, installation traffic and dead letters ---------------------------------------------

STATE_EXAMPLES = EXAMPLES / "state"


def state_case(path: Path) -> tuple[dict, bytes]:
    case = json.loads(path.read_text(encoding="utf-8"))
    return case, case["document_text"].encode("utf-8")


@pytest.mark.parametrize("path", sorted((STATE_EXAMPLES / "valid").rglob("*.json")),
                         ids=lambda path: path.relative_to(STATE_EXAMPLES / "valid").as_posix())
def test_valid_state_records_are_accepted(path: Path) -> None:
    document = json.loads(path.read_text(encoding="utf-8"))
    validator("state.schema.json").validate(document)
    validator(REGISTRY["state_records"][document["record"]]["body"]).validate(document["body"])
    verified = fixtures.verify_state(path.read_bytes())
    assert verified.document.record == path.parent.name
    model = kinds.STATE_RECORDS[document["record"]].body_model
    assert model.dump_python(verified.body, mode="json", exclude_none=True, by_alias=True) == document["body"]


@pytest.mark.parametrize("path", sorted((STATE_EXAMPLES / "invalid").glob("*.json")), ids=lambda path: path.stem)
def test_invalid_state_records_are_refused_with_their_code_at_their_place(path: Path) -> None:
    case, data = state_case(path)
    with pytest.raises(FrameRefused) as refused:
        fixtures.verify_state(data, case["context"])
    assert (refused.value.code, refused.value.at) == (case["refusal"], case["at"]), refused.value


def test_state_examples_with_two_defects_name_the_later_refusal() -> None:
    """State reports are refused in the registry's order too; each two-defect example lists the later code."""

    order = list(kinds.VERIFICATION_REFUSALS)
    pairs = set()
    for path in (STATE_EXAMPLES / "invalid").glob("*.json"):
        case = json.loads(path.read_text(encoding="utf-8"))
        for later in case.get("also", []):
            assert order.index(later) > order.index(case["refusal"]), path.stem
            pairs.add((case["refusal"], later))
    assert {("bad_signature", "wrong_issuer"), ("revoked", "epoch_too_old"), ("epoch_too_old", "wrong_team"),
            ("wrong_issuer", "invalid_body"), ("wrong_team", "expired"), ("expired", "invalid_body"),
            ("replayed", "invalid_body")} <= pairs


def test_every_state_record_has_a_valid_example() -> None:
    trust = {json.loads(path.read_text())["record"] for path in (EXAMPLES / "trust").rglob("*.json") if path.name != "anchors.json"}
    reports = {path.parent.name for path in (STATE_EXAMPLES / "valid").rglob("*.json")}
    assert set(REGISTRY["state_records"]) <= trust | reports


def state_example(name: str) -> dict:
    document = json.loads((STATE_EXAMPLES / "valid" / name).read_text(encoding="utf-8"))
    return {key: value for key, value in document.items() if key not in {"algorithm", "body_digest", "signature"}}


def signed_state(document: dict) -> bytes:
    return json.dumps(sign_state(document, fixtures.private_key(document["writer"]["key_id"]))).encode()


@pytest.mark.parametrize("record", ["agent/lead-busy.json", "placement/lead.json", "team_view/roster.json"])
def test_state_records_cannot_claim_a_team_the_writer_does_not_serve(record: str) -> None:
    document = state_example(record)
    document["key"] = document["key"].replace("team_example", "another_team")
    if "team" in document["body"]:
        document["body"]["team"] = "another_team"
    with pytest.raises(FrameRefused) as refused:
        fixtures.verify_state(signed_state(document))
    assert refused.value.code == "wrong_team"


def test_a_host_cannot_write_another_hosts_liveness() -> None:
    document = state_example("host/lead-host.json")
    document["writer"].update(runtime="worker-host-1", key_id="test-worker-key-1")
    with pytest.raises(FrameRefused) as refused:
        fixtures.verify_state(signed_state(document))
    assert (refused.value.code, refused.value.at) == ("invalid_body", "/body/runtime")


OTHER_CONTRACT = "5d1f8a0c6b7e4f3a2b1c0d9e8f7a6b5c4d3e2f1a0b9c8d7e6f5a4b3c2d1e0f9a"


def host_record_of_another_contract() -> dict:
    """A host record from a pre-release revision whose host record has other fields than this one's."""

    document = state_example("host/lead-host.json")
    document["body"]["contract_sha256"] = OTHER_CONTRACT
    del document["body"]["health"]
    document["body"]["queue_depths"] = {"inbox": 3}
    return document


def test_a_host_record_of_another_contract_is_accepted_without_its_body(prerelease_protocol) -> None:
    """README, "Versions": the digest is read before the body, so the reader can tell the host runs another contract.

    The record stays authentic, so the team services keep counting the host's custody windows
    from it and its tasks never get a second holder without a person's override.
    """

    record = fixtures.verify_state(signed_state(host_record_of_another_contract()))
    assert record.other_contract and record.their_contract_sha256 == OTHER_CONTRACT
    assert record.body is None and record.document.record == "host"
    assert record.signer is not None and record.signer.runtime == "lead-host-1"


def test_a_host_record_of_this_contract_is_still_read_strictly(prerelease_protocol) -> None:
    document = host_record_of_another_contract()
    document["body"]["contract_sha256"] = fixtures.EXAMPLE_CONTRACT_SHA256
    with pytest.raises(FrameRefused) as refused:
        fixtures.verify_state(signed_state(document))
    assert refused.value.code == "invalid_body"


def test_a_host_record_of_another_contract_is_still_checked_for_its_signature(prerelease_protocol) -> None:
    document = host_record_of_another_contract()
    data = json.loads(signed_state(document))
    data["sequence"] += 1
    with pytest.raises(FrameRefused) as refused:
        fixtures.verify_state(json.dumps(data).encode())
    assert refused.value.code == "bad_signature"


@pytest.mark.parametrize("field", ["key", "runtime"])
def test_a_host_record_of_another_contract_still_names_the_host_that_signed_it(
    field: str, prerelease_protocol
) -> None:
    """A host writes only its own liveness, also on another contract: otherwise any host could tell readers that
    another host, the team services included, runs another contract, and make them drain it."""

    document = host_record_of_another_contract()
    if field == "key":
        document["key"] = "worker-host-1"
    else:
        document["body"]["runtime"] = "worker-host-1"
    with pytest.raises(FrameRefused) as refused:
        fixtures.verify_state(signed_state(document))
    assert (refused.value.code, refused.value.at) == ("invalid_body", "/key" if field == "key" else "/body/runtime")


def test_a_released_label_reads_every_host_record_strictly() -> None:
    """A released label (1.0) compares only the label and its minor, so the digest no longer decides how a record is read."""

    assert wire_trust.PROTOCOL == "1.11"
    with pytest.raises(FrameRefused) as refused:
        fixtures.verify_state(signed_state(host_record_of_another_contract()))
    assert refused.value.code == "invalid_body"


def test_a_released_label_accepts_valid_host_record_with_another_contract_digest() -> None:
    """Under Protocol 1.0, a valid host record carrying another contract_sha256 is accepted normally."""

    assert wire_trust.PROTOCOL == "1.11"
    document = state_example("host/lead-host.json")
    document["body"]["contract_sha256"] = OTHER_CONTRACT
    record = fixtures.verify_state(signed_state(document))
    assert not record.other_contract and record.their_contract_sha256 is None
    assert record.body is not None and record.body.contract_sha256 == OTHER_CONTRACT


@pytest.mark.parametrize("label", ["1.0-pre", "1.1-pre"])
def test_a_released_label_refuses_prerelease_state_records(label: str) -> None:
    """Released Protocol 1.0 refuses pre-release state records (including newer minor with unknown fields) at /protocol."""

    document = state_example("agent/lead-busy.json")
    document["protocol"] = label
    document["future_note"] = "unknown envelope field"
    document["body"]["future_detail"] = "unknown body field"
    with pytest.raises(FrameRefused) as refused:
        fixtures.verify_state(signed_state(document))
    assert (refused.value.code, refused.value.at) == ("malformed", "/protocol")


def join_or_renewal_of_another_contract(kind: str) -> dict:
    """A join or renewal from a pre-release revision whose body has other fields than this one's."""

    frame = fixtures.example_frame(kind, "full")
    frame["body"]["contract_sha256"] = OTHER_CONTRACT
    frame["body"]["queue_depths"] = {"inbox": 3}
    # Fields this revision compares before the schema, moved elsewhere by the other one.
    renamed = "runtime" if kind == "host.join" else "certificate_id"
    frame["body"]["host"] = {renamed: frame["body"].pop(renamed)}
    return frame


@pytest.mark.parametrize("kind", ["host.join", "host.renew"])
def test_a_join_or_renewal_of_another_contract_is_read_for_its_digest_before_its_body(
    kind: str, prerelease_protocol
) -> None:
    """README, "Versions": the authority reads the digest first, so a host of another revision learns
    ``protocol_mismatch`` rather than a refusal of a body shaped by another contract.
    """

    frame = join_or_renewal_of_another_contract(kind)
    verified = fixtures.verify(fixtures.resign(frame), frame)
    assert verified.other_contract and verified.their_contract_sha256 == OTHER_CONTRACT
    assert verified.body is None and verified.frame.kind == kind
    assert (verified.certificate is None) == (kind == "host.join")


@pytest.mark.parametrize("kind", ["host.join", "host.renew"])
def test_a_join_or_renewal_of_this_contract_is_still_read_strictly(kind: str, prerelease_protocol) -> None:
    frame = join_or_renewal_of_another_contract(kind)
    frame["body"]["contract_sha256"] = fixtures.EXAMPLE_CONTRACT_SHA256
    refused = refusal(fixtures.resign(frame), frame)
    assert refused.code == "wrong_issuer" and refused.at.startswith("/body/")


@pytest.mark.parametrize("kind", ["host.join", "host.renew"])
def test_a_released_label_reads_every_join_and_renewal_strictly(kind: str) -> None:
    assert wire_trust.PROTOCOL == "1.11"
    frame = join_or_renewal_of_another_contract(kind)
    assert refusal(fixtures.resign(frame), frame).code == "wrong_issuer"


@pytest.mark.parametrize("kind", ["host.join", "host.renew"])
def test_a_released_label_accepts_valid_join_and_renewal_with_another_contract_digest(kind: str) -> None:
    """Under Protocol 1.0, a valid join or renewal with another contract_sha256 is accepted normally."""

    assert wire_trust.PROTOCOL == "1.11"
    frame = fixtures.example_frame(kind, "full")
    frame["body"]["contract_sha256"] = OTHER_CONTRACT
    verified = fixtures.verify(fixtures.resign(frame), frame)
    assert not verified.other_contract and verified.their_contract_sha256 is None
    assert verified.body is not None and verified.body.contract_sha256 == OTHER_CONTRACT


def join_and_renewal_cases() -> list[Path]:
    """The invalid joins and renewals whose refusal survives giving them another digest and signing again."""

    cases = []
    for path in invalid_examples():
        case, _ = invalid_case(path)
        sent = json.loads(case["frame_text"])
        if sent.get("kind") in {"host.join", "host.renew"} and case.get("signing", "after") == "after" \
                and "pad_to_bytes" not in case and case["at"] != "/body/contract_sha256":
            cases.append(path)
    return cases


@pytest.mark.parametrize("path", join_and_renewal_cases(), ids=lambda path: path.stem)
def test_another_contracts_join_or_renewal_is_refused_only_for_what_precedes_its_body(
    path: Path, prerelease_protocol
) -> None:
    """Everything a join or renewal of another contract is checked for comes before its body.

    Its signature (and a join's presented key, which that needs), issuer, audience, subject,
    times and replay are checked as for any frame; its body, and the idempotency key made
    from it, are not read.
    """

    case, _ = invalid_case(path)
    frame = json.loads(case["frame_text"])
    frame["body"]["contract_sha256"] = OTHER_CONTRACT
    data = fixtures.resign(frame)
    if case["at"].startswith("/body/") and not case["at"].startswith("/body/application_key/") \
            or case["at"] == "/idempotency_key":
        verified = fixtures.verify(data, frame, case["context"])
        assert verified.other_contract and verified.body is None
    else:
        refused = refusal(data, frame, case["context"])
        assert (refused.code, refused.at) == (case["refusal"], case["at"]), refused


def test_a_join_of_another_contract_is_still_checked_for_its_signature_time_and_replay(prerelease_protocol) -> None:
    frame = join_or_renewal_of_another_contract("host.join")
    data = json.loads(fixtures.resign(frame))
    data["body"]["queue_depths"]["inbox"] = 4
    assert refusal(json.dumps(data).encode(), data).code == "bad_signature"
    signed = fixtures.resign(frame)
    assert refusal(signed, frame, {"now": "2026-10-22T04:31:00.000Z"}).code == "expired"
    assert refusal(signed, frame, {"replay": {"digest": "another"}}).code == "replayed"


def test_the_generated_code_names_the_contract_digest() -> None:
    record = json.loads((CONTRACT / "generated" / "compatibility.json").read_text(encoding="utf-8"))
    assert kinds.CONTRACT_SHA256 == record["contract_sha256"]
    assert wire_trust.TrustStore("install_example", [], partition_count=96).contract_sha256 == kinds.CONTRACT_SHA256


def test_a_certificate_names_its_connection_class_and_a_remote_hosts_tools() -> None:
    """README, "Access on remote hosts": a host with a tool list decides from signed lists; one without reads the store."""

    store = fixtures.trust_store()
    remote = store.host_certificate("install_example", "remote-host-1", 1)
    local = store.host_certificate("install_example", "worker-host-1", 3)
    assert remote is not None and local is not None
    assert (remote.connection_class, remote.tools) == ("intermittent", frozenset({"fn:files", "fn:web_research",
                                                                                 "cli:soil-sensor"}))
    assert (local.connection_class, local.tools) == ("connected", None)


def test_a_block_list_is_fresh_for_fifteen_minutes_and_usable_until_it_expires() -> None:
    """README, "Access on remote hosts": fresh_check tools need a list at most fresh_seconds old, by the reader's clock."""

    data = (STATE_EXAMPLES / "valid" / "block_list" / "team.json").read_bytes()
    written = parse_timestamp(json.loads(data)["issued_at"])
    fresh_for = timedelta(seconds=kinds.STATE_RECORDS["block_list"].fresh_seconds) + SKEW
    record = fixtures.verify_state(data)
    assert wire_trust.fresh(record, written + fresh_for)
    assert not wire_trust.fresh(record, written + fresh_for + timedelta(milliseconds=1))
    # Older than fresh, the list still serves other tools until it expires.
    later = written + timedelta(days=6)
    revocations = fixtures.current_revocations(later)
    old = fixtures.verify_state(data, {"now": format_timestamp(later)}, trust=fixtures.trust_store(
        extra_documents=[revocations], now=later))
    assert not wire_trust.fresh(old, later)
    # A record without fresh_seconds is never fresh.
    assert not wire_trust.fresh(fixtures.verify_state((STATE_EXAMPLES / "valid" / "placement" / "lead.json").read_bytes()),
                                written)


def test_a_reader_keeps_the_newest_block_list_even_when_it_holds_fewer_blocks() -> None:
    """A newer list may shrink; a copy of the older one written back is refused."""

    data = (STATE_EXAMPLES / "valid" / "block_list" / "team.json").read_bytes()
    record = fixtures.verify_state(data)
    newer = state_example("block_list/team.json")
    newer["sequence"] += 1
    newer["issued_at"] = "2026-10-22T04:45:00.000Z"
    newer["body"]["blocks"] = newer["body"]["blocks"][:1]
    newer_record = fixtures.verify_state(signed_state(newer), {"held": {"sequence": record.document.sequence,
                                                                         "digest": record.digest},
                                                                "now": "2026-10-22T04:45:00.000Z"})
    with pytest.raises(FrameRefused) as refused:
        fixtures.verify_state(data, {"held": {"sequence": newer_record.document.sequence, "digest": newer_record.digest}})
    assert (refused.value.code, refused.value.at) == ("replayed", "/sequence")


def test_team_view_key_must_name_its_body_entry() -> None:
    document = state_example("team_view/roster.json")
    document["key"] = "team_example.task.lead"
    with pytest.raises(FrameRefused) as refused:
        fixtures.verify_state(signed_state(document))
    assert (refused.value.code, refused.value.at) == ("invalid_body", "/key")


def test_state_reports_are_verified_when_read_not_kept() -> None:
    """Whoever writes to a bucket chooses what it holds, so another record type is refused, not trusted."""

    agent = (STATE_EXAMPLES / "valid" / "agent" / "lead-busy.json").read_bytes()
    certificate = (EXAMPLES / "trust" / "certificates" / "lead-host-1.json").read_bytes()
    for read in (lambda: fixtures.trust_store().add(agent, now=fixtures.NOW), lambda: fixtures.verify_state(certificate, record="placement"),
                 lambda: fixtures.verify_state(agent, record="placement")):
        with pytest.raises(FrameRefused) as refused:
            read()
        assert (refused.value.code, refused.value.at) == ("malformed", "/record")
    with pytest.raises(ValueError, match="kept with add"):
        fixtures.verify_state(certificate)
    with pytest.raises(ValueError, match="time zone"):
        fixtures.trust_store().verify(agent, record="agent", now=fixtures.NOW.replace(tzinfo=None))


def _next_minor_protocol() -> str:
    """Return the next protocol minor label above ``kinds.PROTOCOL`` for newer-minor compatibility tests."""

    major, minor_part = kinds.PROTOCOL.split(".", 1)
    return f"{major}.{int(minor_part.split('-', 1)[0]) + 1}"


def test_a_newer_minors_record_loses_unknown_optional_fields_and_the_same_minors_is_refused() -> None:
    """README, "Versions": records follow the frames' rule, so a certificate can gain optional fields within protocol 1."""

    document = state_example("agent/lead-busy.json")
    document["future_note"] = "an envelope field this version does not know"
    document["body"]["future_detail"] = "a body field this version does not know"
    with pytest.raises(FrameRefused) as refused:
        fixtures.verify_state(signed_state(document))
    assert refused.value.code == "malformed"
    document["protocol"] = _next_minor_protocol()
    verified = fixtures.verify_state(signed_state(document))
    assert not hasattr(verified.body, "future_detail") and verified.body.agent == "lead"
    del document["future_note"]
    document["protocol"] = kinds.PROTOCOL
    with pytest.raises(FrameRefused) as refused:
        fixtures.verify_state(signed_state(document))
    assert (refused.value.code, refused.value.at) == ("invalid_body", "/body/future_detail")


def test_a_reader_accepts_the_record_it_holds_and_newer_ones_only() -> None:
    """A placement's signed sequence is its fencing token: a copy written back to the bucket is never newer."""

    data = (STATE_EXAMPLES / "valid" / "placement" / "lead.json").read_bytes()
    record = fixtures.verify_state(data)
    held = {"sequence": record.document.sequence, "digest": record.digest}
    fixtures.verify_state(data, {"held": held})
    newer = state_example("placement/lead.json")
    newer.update(sequence=2)
    newer["body"]["reason"] = "rebalanced"
    fixtures.verify_state(signed_state(newer), {"held": held})
    same_sequence = dict(newer, sequence=record.document.sequence)
    with pytest.raises(FrameRefused) as refused:
        fixtures.verify_state(signed_state(same_sequence), {"held": held})
    assert (refused.value.code, refused.value.at) == ("replayed", "/sequence")


@pytest.mark.parametrize("operation", ["join", "renew"])
def test_asyncapi_installation_subjects_match_the_authority_subscription(operation: str) -> None:
    document = json.loads((CONTRACT / "generated/asyncapi.json").read_text())
    channel_id = EXPORT.channel_name(REGISTRY["kinds"][f"host.{operation}"]["address"])
    assert document["channels"][channel_id]["address"] == "ua.v1._install.{sender}.svc"
    authority = json.loads((CONTRACT / "generated/permissions/installation_authority.json").read_text())
    assert "ua.v1._install.*.svc" in authority["subscribe"]


def test_a_notice_names_a_refusal_up_to_the_last_field_the_schema_knows() -> None:
    """README, "Dead letters": an unknown field's name, which the sender chose, never reaches the notice."""

    name = "dear_bob_my_password_is_hunter2"
    stop = signed_example()
    stop["body"][name] = 1
    refused = refusal(fixtures.resign(stop), stop)
    assert (refused.code, refused.at, refused.known_at) == ("invalid_body", f"/body/{name}", "/body")
    frame = signed_example()
    frame[name] = 1
    refused = refusal(fixtures.resign(frame), frame)
    assert (refused.code, refused.known_at) == ("malformed", "")
    # A newer minor's reply whose certificate, labelled with this minor, holds a field it does not know.
    reply = fixtures.example_frame("host.join.reply", "ok")
    reply["protocol"] = _next_minor_protocol()
    reply["body"]["certificate"][name] = 1
    refused = refusal(fixtures.resign(reply), reply)
    assert (refused.code, refused.at, refused.known_at) == ("invalid_body", f"/body/certificate/{name}", "/body/certificate")
    notice = fixtures.example_frame("dlq.notice", "bad-signature")["body"]
    assert validator("bodies/dlq.notice.schema.json").is_valid(dict(notice, pointer="/body"))
    assert not validator("bodies/dlq.notice.schema.json").is_valid(dict(notice, pointer="/body/Dear Bob, my password"))


def test_dead_letter_examples_name_a_stream_the_contract_has() -> None:
    """A notice's original names the stream the message sat in: the one transport.yaml stores its subject in."""

    from custom_messages.wire.partitions import agent_partition, signed_subject_of

    checked = 0
    for path in sorted((EXAMPLES / "valid" / "dlq.notice").glob("*.json")):
        body = json.loads(path.read_text(encoding="utf-8"))["body"]
        if body["reason"] == "upgrade_old_format":  # the old work stream, named by the operator's prefix
            continue
        assert validator("bodies/dlq.notice.schema.json").is_valid(body), path.name
        subject, team = body["original"]["subject"], body["original"]["subject"].split(".")[2]
        signed = signed_subject_of(subject)
        tokens = signed.split(".")
        partition = agent_partition(team, tokens[6]) if tokens[4] == "work" and tokens[5] in ("agent", "control") else None
        names = {template.format(team=team, partition=partition) for template, stream in TRANSPORT["streams"].items()
                 if any(re.fullmatch(pattern.replace("{team}", re.escape(team)).replace("{partition}", str(partition))
                                     .replace(".", r"\.").replace("*", r"[^.]+").replace(">", ".+"), subject)
                        for pattern in stream["subjects"])}
        assert names == {body["original"]["stream"]}, path.name
        checked += 1
    assert checked


def test_dead_letter_senders_can_publish_raw_copies_under_their_own_id() -> None:
    for role in REGISTRY["kinds"]["dlq.notice"]["senders"]:
        document = json.loads((CONTRACT / f"generated/permissions/{role}.json").read_text())
        assert "ua.v1.{team}.{self}.dlq.raw.*" in document["publish"]
        assert not any("ua.v1.{team}.*.dlq.raw" in subject for subject in document["publish"])


def join_frame(key_id: str = "test-lead-key-1", public_key_of: str | None = None) -> dict:
    """The join example, from lead-host-1 presenting ``public_key_of``'s key under ``key_id``."""

    document = fixtures.example_frame("host.join", "full")
    document["issuer"].update(runtime="lead-host-1", key_id=key_id)
    document["subject"] = "ua.v1._install.lead-host-1.svc"
    document["body"]["runtime"] = "lead-host-1"
    document["body"]["application_key"] = {"key_id": key_id,
                                           "public_key": fixtures.KEYS[public_key_of or key_id]["public_key"]}
    document["idempotency_key"] = registry_key(document)
    return document


def without_lead_host() -> TrustStore:
    return fixtures.trust_store(remove=["certificates/lead-host-1.json", "sessions/lead.json"])


@pytest.mark.parametrize("known", [False, True])
def test_join_proves_possession_even_when_the_key_is_known(known: bool) -> None:
    store = fixtures.trust_store() if known else without_lead_host()
    document = join_frame()
    signed = json.dumps(sign_frame(document, fixtures.private_key("test-lead-key-1"))).encode()
    verified = fixtures.verify(signed, document, trust=store)
    assert verified.frame.kind == "host.join" and verified.certificate is None
    document = join_frame(public_key_of="test-worker-key-1")
    signed = json.dumps(sign_frame(document, fixtures.private_key("test-lead-key-1"))).encode()
    assert refusal(signed, document, trust=fixtures.trust_store() if known else without_lead_host()).code == (
        "unknown_key" if known else "bad_signature")


def test_known_join_key_id_cannot_be_reassigned_to_another_public_key() -> None:
    document = join_frame(public_key_of="test-worker-key-1")
    signed = json.dumps(sign_frame(document, fixtures.private_key("test-worker-key-1"))).encode()
    refused = refusal(signed, document)
    assert (refused.code, refused.at) == ("unknown_key", "/issuer/key_id")


def test_lost_join_reply_can_be_recovered_after_the_key_becomes_known() -> None:
    document = join_frame()
    data = json.dumps(sign_frame(document, fixtures.private_key("test-lead-key-1"))).encode()
    fixtures.verify(data, document, trust=without_lead_host())
    fixtures.verify(data, document, {"minimum_epochs": [{"installation": "install_example", "membership": 9, "revocation": 9}]})
    assert refusal(data, document, {"trust": {"add": ["extra/lead-host-revoked-after-issue.json"]}}).code == "revoked"


# The identity point as a public key, and a signature that verifies under it for every message:
# R is the identity and S is zero.
IDENTITY_KEY = "AQAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
FORGED_SIGNATURE = b64url(b64url_decode(IDENTITY_KEY) + bytes(32))


def test_a_join_presenting_a_small_order_key_is_refused_though_its_forged_signature_verifies() -> None:
    document = join_frame()
    document["body"]["application_key"]["public_key"] = IDENTITY_KEY
    document["idempotency_key"] = registry_key(document)
    signed = sign_frame(document, fixtures.private_key("test-lead-key-1"))
    signed["signature"] = FORGED_SIGNATURE
    Ed25519PublicKey.from_public_bytes(b64url_decode(IDENTITY_KEY)).verify(
        b64url_decode(FORGED_SIGNATURE), signing_bytes(signed))
    refused = refusal(json.dumps(signed).encode(), signed, trust=without_lead_host())
    assert (refused.code, refused.at) == ("unknown_key", "/body/application_key/public_key")


def test_a_rotation_to_a_small_order_key_is_refused_though_its_forged_proof_verifies() -> None:
    document = fixtures.example_frame("host.renew", "rotate")
    rotation = document["body"]["application_key_rotation"]
    rotation["key"]["public_key"] = IDENTITY_KEY
    rotation["proof"] = FORGED_SIGNATURE
    Ed25519PublicKey.from_public_bytes(b64url_decode(IDENTITY_KEY)).verify(
        b64url_decode(FORGED_SIGNATURE), wire_frame.renew_key_proof_bytes(document))
    document["idempotency_key"] = registry_key(document)
    signed = sign_frame(document, fixtures.private_key("test-lead-key-1"))
    refused = refusal(json.dumps(signed).encode(), signed)
    assert (refused.code, refused.at) == ("invalid_body", "/body/application_key_rotation/proof")


def test_a_join_speaks_only_for_its_host_in_the_installation_scope() -> None:
    document = join_frame()
    document["issuer"]["team"] = "team_example"
    data = json.dumps(sign_frame(document, fixtures.private_key("test-lead-key-1"))).encode()
    assert refusal(data, document).code == "wrong_issuer"


def test_queued_work_is_judged_by_its_certificate_not_the_epoch_minimum() -> None:
    frame = signed_example()
    minimum = {"minimum_epochs": [{"installation": "install_example", "runtime": "lead-host-1", "membership": 4}]}
    fixtures.verify(json.dumps(frame).encode(), frame, minimum)
    pause = fixtures.example_frame("agent.pause")
    assert refusal(json.dumps(pause).encode(), pause, minimum).code == "epoch_too_old"
    # A dead-letter notice waits in its team's UA1_DLQ_<team> like queued work.
    notice = fixtures.example_frame("dlq.notice", "bad-signature")
    worker_minimum = {"minimum_epochs": [{"installation": "install_example", "runtime": "worker-host-1", "membership": 9}]}
    fixtures.verify(json.dumps(notice).encode(), notice, worker_minimum)


def test_renewal_rotation_signing_vector() -> None:
    vector = json.loads((CONTRACT / "signing-vectors/key-rotation.json").read_text())
    document = fixtures.example_frame("host.renew", "rotate")
    before = copy.deepcopy(document)
    assert wire_frame.renew_key_proof_bytes(document).hex() == vector["signing_bytes_hex"]
    assert document["body"]["application_key_rotation"]["proof"] == vector["proof"]
    signed = wire_frame.sign_renew_key_proof(document, fixtures.private_key(vector["new_key"]))
    assert sign_frame(signed, fixtures.private_key(vector["old_key"])) == document
    assert document == before, "signing must not mutate the caller's frame"


def test_rotation_proof_covers_a_newer_minors_unknown_fields() -> None:
    document = fixtures.example_frame("host.renew", "rotate")
    document["protocol"] = _next_minor_protocol()
    document["body"]["application_key_rotation"]["future_option"] = "original"
    document = sign_frame(wire_frame.sign_renew_key_proof(document, fixtures.private_key("test-lead-key-2")),
                          fixtures.private_key("test-lead-key-1"))
    fixtures.verify(json.dumps(document).encode(), document)
    document["body"]["application_key_rotation"]["future_option"] = "changed"
    assert refusal(fixtures.resign(document), document).code == "invalid_body"


def test_a_host_that_has_not_joined_may_only_ask_to_join_and_read_its_joins_replies() -> None:
    """README, "NATS users and the account": a leftover bootstrap login hears none of the joined host's replies."""

    joining = role_permissions(EXPORT.JOINING)
    assert joining == {"role": EXPORT.JOINING, "publish": ["ua.v1._install.{self}.svc"],
                       "subscribe": ["_INBOX.{self}.join.>"]}
    assert EXPORT.JOINING not in REGISTRY["host_roles"]


def test_every_process_has_a_nats_user_and_the_account_carries_the_partition_mappings() -> None:
    """README, "NATS users and the account" (A8; decisions 88 and 89)."""

    account = TRANSPORT["nats_account"]
    owner = TRANSPORT["topology_owner"]
    assert account["mode"] == "operator" and account["signing_key_holder"] == owner == "installation_authority"
    assert account["account_settings"] == {"jetstream": True, "mappings": "partitions.account_mappings"}
    assert TRANSPORT["partitions"]["account_mappings"]
    users = account["users"]
    # The authority's own user and the bootstrap user exist before any certificate does; a remote
    # host's bootstrap user comes from the authority, after the installation started.
    assert users[owner] == {"permissions": owner, "issued_by": "launcher", "carried_in": "trust_folder"}
    assert users[EXPORT.JOINING] == {"permissions": EXPORT.JOINING, "issued_by": ["launcher", owner],
                                     "carried_in": "bootstrap_bundle"}
    assert users["host"] == {"permissions": "certificate_roles", "issued_by": owner,
                             "carried_in": ["host.join.reply", "host.renew.reply"]}
    for role in (owner, EXPORT.JOINING):
        assert (CONTRACT / "generated" / "permissions" / f"{role}.json").is_file()
    readme = (CONTRACT / "README.md").read_text(encoding="utf-8")
    assert "**NATS users and the account.**" in readme and "(\"NATS users and the account\")" in readme


@pytest.mark.parametrize(
    ("change", "problem"),
    [
        (lambda t: t.pop("nats_account"), "operator mode"),
        (lambda t: t["nats_account"].update(mode="server_config"), "operator mode"),
        (lambda t: t["nats_account"].update(signing_key_holder="team_services"), "holds the account's signing key"),
        # Without the mappings no agent's queue reaches its partition stream.
        (lambda t: t["nats_account"]["account_settings"].pop("mappings"), "account_settings are"),
        (lambda t: t["nats_account"]["account_settings"].update(jetstream=False), "account_settings are"),
        (lambda t: t["nats_account"]["users"].pop("joining_host"), "users are"),
        (lambda t: t["nats_account"]["users"]["joining_host"].pop("carried_in"), "users are"),
        (lambda t: t["nats_account"]["users"]["joining_host"].update(permissions="worker_host"), "users.joining_host is"),
        (lambda t: t["nats_account"]["users"]["joining_host"].update(issued_by="launcher"), "users.joining_host is"),
        (lambda t: t["nats_account"]["users"]["host"].update(issued_by="launcher"), "users.host is"),
        (lambda t: t["nats_account"]["users"]["host"].update(carried_in=["host.join.reply"]), "users.host is"),
    ],
)
def test_nats_account_settings_and_users_the_contract_cannot_keep_are_refused(change, problem: str) -> None:
    transport = copy.deepcopy(TRANSPORT)
    change(transport)
    with pytest.raises(EXPORT.ContractError, match=re.escape(problem)):
        EXPORT.check_nats_account(REGISTRY, transport, loaded_schemas())


def test_only_the_authority_may_answer_a_kind_whose_reply_carries_a_credential() -> None:
    registry = copy.deepcopy(REGISTRY)
    registry["kinds"]["host.renew"]["receivers"] = ["installation_authority", "team_services"]
    with pytest.raises(EXPORT.ContractError, match="only installation_authority answers host.renew"):
        EXPORT.check_nats_account(registry, TRANSPORT, loaded_schemas())


def text_content_forms(node: object) -> set[str]:
    """The forms (inline, blob) of every text_content value in an example."""

    if isinstance(node, list):
        return set().union(*(text_content_forms(item) for item in node))
    if not isinstance(node, dict):
        return set()
    own = {node["type"]} if set(node) in ({"type", "text"}, {"type", "ref"}) and node.get("type") in {"inline", "blob"} \
        else set()
    return own.union(*(text_content_forms(value) for value in node.values()))


def test_knowledge_text_that_may_be_long_has_a_blob_form_and_examples_show_both() -> None:
    """README, "Knowledge" (A6): long text is text_content, and every other text is bounded at long_text."""

    schemas = loaded_schemas()
    EXPORT.check_knowledge_text(REGISTRY, schemas)
    resolver = EXPORT.ModelWriter(schemas)
    carrying = [label for name, entry in REGISTRY["kinds"].items() if name.startswith(EXPORT.KNOWLEDGE_PREFIX)
                for label, file in ((name, entry["body"]), (f"{name}.reply", entry.get("reply", {}).get("body")))
                if file and EXPORT.reaches_blob(resolver, file, schemas[file], set())]
    assert {"knowledge.write", "knowledge.add_note", "knowledge.read.reply", "knowledge.history.reply",
            "knowledge.publish_contribution", "knowledge.read_contribution.reply"} <= set(carrying)
    for label in carrying:
        forms = set().union(*(text_content_forms(json.loads(path.read_text(encoding="utf-8"))["body"])
                              for path in (EXAMPLES / "valid" / label).glob("*.json")))
        assert forms == {"inline", "blob"}, label


@pytest.mark.parametrize(
    ("field", "change"),
    [
        ("summary", {"type": "string", "maxLength": 40000}),
        ("summary", {"type": "string"}),
        ("summary", {"type": "string", "pattern": "^[a-z ]+$"}),
        ("summary", {"type": "string", "pattern": "^[a-z]{1,}$"}),
        # A pattern bounded above long_text's length, alone or by nested repetitions.
        ("summary", {"type": "string", "pattern": "^[a-z]{0,40000}$"}),
        ("summary", {"type": "string", "pattern": "^(?:[a-z]{0,200}){0,200}$"}),
        ("summary", {"type": "string", "pattern": "^(?:ab|c*)$"}),
        # {,n}: Python reads it as 0 to n, so it is no literal; a pattern the count cannot read is unbounded.
        ("summary", {"type": "string", "pattern": "^[a-z ]{,40000}$"}),
        ("summary", {"type": "string", "pattern": "^(?:[a-z ]{,200}){0,200}$"}),
        # Stacked repetitions: counted as text before, matched as 100,000 and 40,000 characters by Pydantic.
        ("summary", {"type": "string", "pattern": "^[a-z]{100}{1000}$"}),
        ("summary", {"type": "string", "pattern": "^[a-z]{0,200}{0,200}$"}),
        # Schema forms the contract's Knowledge schemas do not use yet are walked too.
        ("summary", {"type": ["string", "null"]}),
        ("summary", {"anyOf": [{"type": "string"}, {"type": "null"}]}),
        ("summary", {"allOf": [{"type": "string"}]}),
        ("summary", {"type": "array", "prefixItems": [{"type": "string"}]}),
        ("summary", {"type": "object", "patternProperties": {"^x": {"type": "string"}}}),
    ],
)
def test_a_knowledge_text_that_could_exceed_long_text_inline_is_refused(field: str, change: dict) -> None:
    schemas = copy.deepcopy(loaded_schemas())
    file = REGISTRY["kinds"]["knowledge.write"]["body"]
    schemas[file]["properties"][field] = change
    with pytest.raises(EXPORT.ContractError, match=re.escape(f"knowledge.write text at ['/{field}")):
        EXPORT.check_knowledge_text(REGISTRY, schemas)


def test_bounded_knowledge_text_patterns_pass() -> None:
    schemas = copy.deepcopy(loaded_schemas())
    file = REGISTRY["kinds"]["knowledge.write"]["body"]
    # A + inside a character class is a literal, and {1,80} has an upper bound.
    schemas[file]["properties"]["summary"] = {"type": "string", "pattern": "^[a-z+*]{1,80}$"}
    EXPORT.check_knowledge_text(REGISTRY, schemas)
    # Exactly long_text's length, by nested repetitions; a maxLength under the limit decides over a pattern.
    schemas[file]["properties"]["summary"] = {"type": "string", "pattern": "^(?:[a-z]{0,128}){0,256}$"}
    EXPORT.check_knowledge_text(REGISTRY, schemas)
    schemas[file]["properties"]["summary"] = {"type": "string", "maxLength": 80, "pattern": "^[a-z]+$"}
    EXPORT.check_knowledge_text(REGISTRY, schemas)


@pytest.mark.parametrize(("pattern", "longest"), [
    ("^[A-Za-z0-9][A-Za-z0-9_-]{0,23}$", 24),
    ("^[A-Za-z0-9][A-Za-z0-9_-]{0,24}$", 25),
    ("^a(?:b|cd{2,5})?e$", 8),
    ("^x{3}?$", 3),
    ("^\\{[a-z]{2}\\}$", 4),
    ("^[a-z+*]{1,80}$", 80),
    ("^(?:[a-z]{0,200}){0,200}$", 40000),
    ("^[a-z]{1,}$", None),
    ("^(?:ab|c+)$", None),
    ("^[a-z ]{,40000}$", None),
    ("^[a-z]{100}{1000}$", None),
])
def test_a_patterns_longest_match_counts_every_repetition(pattern: str, longest: int | None) -> None:
    assert EXPORT.pattern_longest_match(pattern) == longest


def renewed_lead_certificate(*, issued_at: str = "2026-10-22T04:30:00.000Z", epoch: int = 4,
                             key_id: str = "test-lead-key-2") -> bytes:
    """The certificate the rotation example's reply carries, issued at ``issued_at``."""

    document = copy.deepcopy(fixtures.example_frame("host.renew.reply", "ok")["body"]["certificate"])
    document["key"] = f"host.install_example.lead-host-1.{epoch}"
    document["body"].update(membership_epoch=epoch, issued_at=issued_at,
                            application_key={"key_id": key_id, "public_key": fixtures.KEYS[key_id]["public_key"]})
    document["issued_at"] = issued_at
    document["sequence"] = 2  # a newer record than any held under the same key
    return json.dumps(sign_state(document, fixtures.private_key(document["writer"]["key_id"]))).encode()


def test_a_replaced_certificate_signs_new_frames_only_during_the_overlap() -> None:
    """README, "Trust over time": frames from the replaced key are accepted until a short deadline after renewal."""

    store = fixtures.trust_store(extra_documents=[renewed_lead_certificate(issued_at="2026-10-22T04:20:00.000Z")])
    pause = fixtures.example_frame("agent.pause")
    assert parse_timestamp(pause["issued_at"]) - parse_timestamp("2026-10-22T04:20:00.000Z") > timedelta(
        seconds=kinds.CERTIFICATE_OVERLAP_SECONDS) + SKEW
    refused = refusal(json.dumps(pause).encode(), pause, trust=store)
    assert (refused.code, refused.at) == ("unknown_key", "/issued_at")
    # Within the overlap the old key still signs new frames.
    store = fixtures.trust_store(extra_documents=[renewed_lead_certificate(issued_at="2026-10-22T04:28:00.000Z")])
    fixtures.verify(json.dumps(pause).encode(), pause, trust=store)
    # Queued work issued before the replacement is still judged by the old certificate.
    stop = signed_example()
    store = fixtures.trust_store(extra_documents=[renewed_lead_certificate(issued_at="2026-10-22T04:35:00.000Z")],
                                 now=parse_timestamp("2026-10-22T05:00:00.000Z"))
    fixtures.verify(json.dumps(stop).encode(), stop, {"now": "2026-10-22T05:00:00.000Z"}, trust=store)


@pytest.mark.parametrize("epoch", [3, 2])
def test_a_renewed_certificate_needs_a_higher_epoch(epoch: int) -> None:
    """At the same epoch it would overwrite the certificate queued work still needs (host.<installation>.<runtime>.<epoch>)."""

    with pytest.raises(FrameRefused) as refused:
        fixtures.trust_store(extra_documents=[renewed_lead_certificate(epoch=epoch)])
    assert (refused.value.code, refused.value.at) == ("invalid_body", "/body/membership_epoch")


def test_a_renewed_certificate_needs_a_higher_epoch_when_it_arrives_first() -> None:
    store = fixtures.trust_store(remove=["certificates/lead-host-1.json"])
    store.add(renewed_lead_certificate(epoch=2), now=fixtures.NOW)
    with pytest.raises(FrameRefused) as refused:
        store.add((EXAMPLES / "trust/certificates/lead-host-1.json").read_bytes(), now=fixtures.NOW)
    assert (refused.value.code, refused.value.at) == ("invalid_body", "/body/membership_epoch")


def test_a_rotation_retried_after_a_lost_reply_is_accepted_once_its_certificate_is_known() -> None:
    document = fixtures.example_frame("host.renew", "rotate")
    fixtures.verify(json.dumps(document).encode(), document, trust=fixtures.trust_store(extra_documents=[renewed_lead_certificate()]))
    # The same key id with another public key is not a retry.
    document["body"]["application_key_rotation"]["key"]["public_key"] = fixtures.KEYS["test-gateway-key-1"]["public_key"]
    refused = refusal(fixtures.resign(document), document, trust=fixtures.trust_store(extra_documents=[renewed_lead_certificate()]))
    assert (refused.code, refused.at) == ("invalid_body", "/body/application_key_rotation/key/key_id")


def test_a_new_host_verifies_its_join_reply_from_the_bootstrap_records_alone() -> None:
    """The bootstrap bundle: the authority keys, the authority hosts' certificates and the revocations (README)."""

    bootstrap = fixtures.trust_store(remove=[name for name in fixtures.default_records()
                                             if name not in {"certificates/authority-1.json", "revocations/install_example.json"}])
    reply = fixtures.example_frame("host.join.reply", "ok")
    verified = fixtures.verify(json.dumps(reply).encode(), reply, trust=bootstrap)
    bootstrap.add(json.dumps(verified.raw["body"]["certificate"]).encode(), now=fixtures.NOW)
    assert bootstrap.host_certificate("install_example", "new-host-1", 1) is not None


@pytest.mark.parametrize("operation", ["join", "renew"])
def test_a_reply_certificate_that_names_two_teams_for_a_one_team_role_is_refused(operation: str) -> None:
    """README "Replies" (C41): even a join that asked for both teams gets no such certificate."""

    reply = fixtures.example_frame(f"host.{operation}.reply", "ok")
    request = copy.deepcopy(next(frame for frame in fixtures.valid_frames().values()
                                 if frame["message_id"] == reply["causation_id"]))
    if operation == "join":
        request["body"]["teams"] = ["team_example", "team_two"]
    certificate = reply["body"]["certificate"]
    assert set(certificate["body"]["roles"]) <= set(kinds.SINGLE_TEAM_ROLES)
    certificate["body"]["teams"] = ["team_example", "team_two"]
    reply["body"]["certificate"] = sign_state(certificate, fixtures.private_key(certificate["writer"]["key_id"]))
    with pytest.raises(FrameRefused) as refused:
        wire_frame.verify_frame(fixtures.resign(reply), trust=fixtures.trust_store(), receiver=fixtures.default_receiver(reply),
                                arrived_on=reply["subject"], now=fixtures.NOW, replay=fixtures.replay_holding(),
                                answering=models.Frame.model_validate(request))
    assert (refused.value.code, refused.value.at) == ("invalid_body", "/body/certificate/body/teams")
    # The same certificate with one team verifies.
    reply["body"]["certificate"]["body"]["teams"] = ["team_example"]
    reply["body"]["certificate"] = sign_state(reply["body"]["certificate"], fixtures.private_key(certificate["writer"]["key_id"]))
    wire_frame.verify_frame(fixtures.resign(reply), trust=fixtures.trust_store(), receiver=fixtures.default_receiver(reply),
                            arrived_on=reply["subject"], now=fixtures.NOW, replay=fixtures.replay_holding(),
                            answering=models.Frame.model_validate(request))


@pytest.mark.parametrize("operation", ["join", "renew"])
@pytest.mark.parametrize("bad", ["record", "body"])
def test_successful_installation_replies_require_a_certificate(operation: str, bad: str) -> None:
    document = fixtures.example_frame(f"host.{operation}.reply", "ok")
    if bad == "record":
        document["body"]["certificate"] = json.loads((STATE_EXAMPLES / "valid" / "team_view" / "roster.json").read_text())
    else:
        del document["body"]["certificate"]["body"]["application_key"]
    assert list(validator(f"bodies/host.{operation}.reply.schema.json").iter_errors(document["body"]))
    assert refusal(fixtures.resign(document), document).code == "invalid_body"


# -- canonical form and encodings ------------------------------------------------------------------

VECTORS = json.loads((CONTRACT / "signing-vectors" / "vectors.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("case", VECTORS["canonical"], ids=lambda case: case["name"])
def test_canonical_form(case) -> None:
    assert canonical.canonical_bytes(canonical.parse(case["input"])).decode("utf-8") == case["canonical"]


@pytest.mark.parametrize("case", VECTORS["canonical_refused"], ids=lambda case: case["name"])
def test_canonical_form_refuses(case) -> None:
    with pytest.raises(CanonicalJsonError):
        canonical.parse(case["input"])


@pytest.mark.parametrize("document", [bytearray(b'{"a":1}'), memoryview(b'{"a":1}')])
def test_byte_like_documents_parse_like_bytes(document) -> None:
    assert canonical.parse(document) == {"a": 1}


@pytest.mark.parametrize("document", [b'\xef\xbb\xbf{"a":1}', '﻿{"a":1}'])
def test_a_byte_order_mark_is_refused(document) -> None:
    with pytest.raises(CanonicalJsonError):
        canonical.parse(document)


@pytest.mark.parametrize("case", VECTORS["base64url_refused"], ids=lambda case: case["name"])
def test_only_one_spelling_of_each_base64url_value_decodes(case) -> None:
    with pytest.raises(ValueError):
        b64url_decode(case["text"])


@pytest.mark.parametrize("case", VECTORS["public_key_refused"], ids=lambda case: case["name"])
def test_a_public_key_outside_the_prime_order_subgroup_is_refused(case) -> None:
    with pytest.raises(ValueError):
        ed25519_public_key(case["text"])


def test_generated_public_keys_are_accepted() -> None:
    for key in fixtures.KEYS.values():
        assert b64url(ed25519_public_key(key["public_key"]).public_bytes_raw()) == key["public_key"]


def test_every_signature_spelling_but_one_is_refused() -> None:
    signature = signed_example()["signature"]
    assert b64url(b64url_decode(signature)) == signature
    alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_"
    respelled = [signature[:-1] + alphabet[alphabet.index(signature[-1]) ^ bits] for bits in range(1, 16)]
    for text in respelled:
        with pytest.raises(ValueError):
            b64url_decode(text)


# -- signing vectors --------------------------------------------------------------------------------

@pytest.mark.parametrize("vector", VECTORS["frames"], ids=lambda vector: vector["name"])
def test_frame_vectors_re_sign_to_the_same_bytes(vector) -> None:
    key = fixtures.private_key(vector["key_id"])
    assert b64url(key.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw)) == vector["public_key"]
    assert signing_bytes(vector["frame"]).hex() == vector["signing_bytes_hex"]
    assert wire_frame.body_digest(vector["frame"]["body"]) == vector["body_digest"]
    resigned = sign_frame(vector["frame"], key)
    assert resigned["signature"] == vector["signature"]
    assert resigned == vector["frame"]


@pytest.mark.parametrize("vector", VECTORS["authority_tokens"], ids=lambda vector: vector["name"])
def test_authority_token_vectors_re_sign_to_the_same_bytes(vector) -> None:
    assert wire_frame.authority_signing_bytes(vector["token"]).hex() == vector["signing_bytes_hex"]
    assert sign_authority_token(vector["token"], fixtures.private_key(vector["key_id"])) == vector["token"]


@pytest.mark.parametrize("vector", VECTORS["states"], ids=lambda vector: vector["name"])
def test_state_record_vectors_re_sign_to_the_same_bytes(vector) -> None:
    assert state_signing_bytes(vector["state"]).hex() == vector["signing_bytes_hex"]
    assert sign_state(vector["state"], fixtures.private_key(vector["key_id"])) == vector["state"]


def test_vector_domains_are_the_registrys() -> None:
    assert VECTORS["domain_prefixes"] == {
        "frame": kinds.SIGNING_DOMAIN + "\n",
        "state": kinds.STATE_SIGNING_DOMAIN + "\n",
        "authority_token": kinds.AUTHORITY_TOKEN_DOMAIN + "\n",
    }


# -- examples ----------------------------------------------------------------------------------------

@pytest.mark.parametrize("path", valid_examples(), ids=lambda path: path.relative_to(EXAMPLES / "valid").as_posix())
def test_valid_examples_are_accepted(path: Path) -> None:
    data = path.read_bytes()
    document = json.loads(data)
    newer_minor = document["protocol"] != kinds.PROTOCOL
    if not newer_minor:
        validator("frame.schema.json").validate(document)
        validator(body_schema_file(document["kind"])).validate(document["body"])
    verified = fixtures.verify(data, document)
    assert verified.frame.kind == path.parent.name
    assert verified.replay_key.message_id == document["message_id"]
    assert (verified.session is not None) == ("session" in document["issuer"])
    assert (verified.authority is not None) == ("authority" in document)
    model, _shape = body_model(document["kind"])
    dumped = model.dump_python(verified.body, mode="json", exclude_none=True, by_alias=True)
    if newer_minor:
        assert set(dumped) < set(document["body"]), "a newer minor's unknown fields were not dropped"
    else:
        assert dumped == document["body"], "the body did not survive a round trip"
        assert models.Frame.model_validate(document).model_dump(mode="json", by_alias=True) == document
    assert document["idempotency_key"] == registry_key(document)


@pytest.mark.parametrize("path", invalid_examples(), ids=lambda path: path.stem)
def test_invalid_examples_are_refused_with_their_code_at_their_place(path: Path) -> None:
    case, data = invalid_case(path)
    assert case["refusal"] in kinds.VERIFICATION_REFUSALS
    refused = refusal(data, json.loads(case["frame_text"]), case["context"])
    assert (refused.code, refused.at) == (case["refusal"], case["at"]), refused


def test_every_refusal_code_but_access_denied_has_an_example() -> None:
    codes = {json.loads(path.read_text())["refusal"] for path in invalid_examples()}
    assert codes == set(kinds.VERIFICATION_REFUSALS) - {"access_denied"}


def test_neighbouring_checks_each_have_a_two_defect_example() -> None:
    """Swapping any two checks fails some example: a reordering always inverts a neighbouring pair.

    An example's ``also`` lists the refusals its further defects would give once the
    first is fixed.
    """

    order = [code for code in kinds.VERIFICATION_REFUSALS if code != "access_denied"]
    covered = set()
    for path in invalid_examples():
        case = json.loads(path.read_text(encoding="utf-8"))
        for later in case.get("also", []):
            assert order.index(later) > order.index(case["refusal"]), path.stem
            covered.add((case["refusal"], later))
    assert {(first, second) for first, second in zip(order, order[1:])} <= covered


# Body fields a receiver checks against its trust store or the request a reply answers:
# a reply's certificate (its signature, single validity window and what it certifies) and
# the end of the credential that comes with it, a key rotation's new key id, public key and
# proof (README, "Installation traffic"), and a session reply's session (its signature,
# writer and what it places; README, "Agent sessions").
RECEIVER_CHECKED = re.compile(r"/body/certificate/(signature|expires_at|body/[a-z_]+)|/body/connection/expires_at"
                              r"|/body/application_key_rotation/(key/key_id|key/public_key|proof)"
                              r"|/body/session/(signature|writer(/runtime)?|body/[a-z_]+)"
                              r"|/body/work/delegation_limits(/allowed_agent_types)?"
                              r"|/body/work/nested_chain(/\d+/(agent_role|task_id|agent_id))?"
                              r"|/body/peer_edge(/(target_agent_type|finding_refs))?"
                              r"|/body/can_answer|/body/purpose/type"
                              r"|/body(/action)?/knowledge_view(/selection/char_count)?"
                              r"|/body(/action)?/referenced_conversations")
ROTATION_PROOF_AT = "/body/application_key_rotation/proof"


def receiver_compares_body(case: dict) -> bool:
    """A missing proof or oversized referenced_conversations fails the schema; receiver rules check the rest."""

    if case["at"] == ROTATION_PROOF_AT and pointed(json.loads(case["frame_text"]), ROTATION_PROOF_AT) is None:
        return False
    if case["at"] in {"/body/referenced_conversations", "/body/action/referenced_conversations"}:
        refs = pointed(json.loads(case["frame_text"]), case["at"])
        if not isinstance(refs, list) or len(refs) > 5:
            return False
    return RECEIVER_CHECKED.fullmatch(case["at"]) is not None


def receiver_only(case: dict) -> bool:
    """Refusals a schema cannot give: they recompute a key, apply a body rule, or compare the body with records.

    README, "Idempotency keys", "What bodies carry" and "Installation traffic".
    """

    kind = json.loads(case["frame_text"])["kind"]
    rules = REGISTRY["kinds"].get(kind, {}).get("body_rules", [])
    places = {rule.get("unique") or rule.get("requires") or rule.get("forbids") or rule.get("allowed") or rule.get("ends_within")
              or rule["any_of"][0].rsplit("/", 1)[0] for rule in rules}
    return case["at"] == "/idempotency_key" or case["at"] in places or receiver_compares_body(case)


@pytest.mark.parametrize("path", [p for p in invalid_examples() if receiver_compares_body(json.loads(p.read_text()))],
                         ids=lambda path: path.stem)
def test_refusals_that_compare_the_body_with_records_pass_the_schema(path: Path) -> None:
    """Only a receiver gives these, so the shared examples are its tests; a schema accepts the body."""

    case = json.loads(path.read_text(encoding="utf-8"))
    document = json.loads(case["frame_text"])
    assert case["refusal"] == "invalid_body"
    assert not list(validator(body_schema_file(document["kind"])).iter_errors(document["body"]))


def schema_checked(path: Path) -> bool:
    """Whether the schemas refuse an invalid example too.

    Every malformed frame and invalid body named by its place, except what only a receiver
    can check: dates that do not exist, new-key proofs that do not verify, keys that are not
    the ones their parts give, and body rules (README, "Canonical form and signatures",
    "Application key rotation", "Idempotency keys" and "What bodies carry").
    """

    case = json.loads(path.read_text(encoding="utf-8"))
    return (case["refusal"] in ("malformed", "invalid_body") and bool(case["at"])
            and path.stem not in {"impossible-date", "objectives-create-impossible-target-date"}
            and not receiver_only(case))


@pytest.mark.parametrize("path", [path for path in invalid_examples() if schema_checked(path)], ids=lambda path: path.stem)
def test_the_schemas_refuse_malformed_frames_and_invalid_bodies_where_named(path: Path) -> None:
    case = json.loads(path.read_text(encoding="utf-8"))
    document = json.loads(case["frame_text"])
    if case["refusal"] == "malformed":
        errors, prefix = list(validator("frame.schema.json").iter_errors(document)), ""
    else:
        errors, prefix = list(validator(body_schema_file(document["kind"])).iter_errors(document["body"])), "/body"
    assert errors
    locations = {prefix + "".join(f"/{part}" for part in error.absolute_path) for error in errors}
    nested = {prefix + "".join(f"/{part}" for part in sub.absolute_path) for error in errors for sub in error.context or ()}
    assert case["at"] in locations | nested or any(case["at"].startswith(location) for location in locations), (locations, nested)


# -- who sent it ----------------------------------------------------------------------------------------

def certificate_record(runtime: str, *, roles: tuple[str, ...], epoch: int = 1,
                       issued_at: str = "2026-10-22T00:00:00.000Z", expires_at: str = "2026-11-21T00:00:00.000Z",
                       key_id: str = "test-worker-key-1", installation: str = "install_example",
                       authority: str = "test-authority-key-1") -> bytes:
    """A host certificate for team_example, signed by ``authority``."""

    body = {
        "certificate_id": f"cert_{runtime}", "installation": installation, "runtime": runtime, "teams": ["team_example"],
        "roles": list(roles), "membership_epoch": epoch, "revocation_epoch": 1,
        "application_key": {"key_id": key_id, "public_key": fixtures.KEYS[key_id]["public_key"]},
        "nats_public_key": "U" + "X" * 55, "agent_types": [], "session_limit": 0, "connection_class": "connected",
        "protocol": kinds.PROTOCOL,
        "deployment": "local", "profile_sha256": "CgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgo",
        "issued_at": issued_at, "expires_at": expires_at,
    }
    document = {"record": "certificate", "protocol": kinds.PROTOCOL, "key": f"host.{installation}.{runtime}.{epoch}",
                "writer": {"type": "authority", "installation": installation, "key_id": authority},
                "sequence": 1, "issued_at": issued_at, "body": body}
    return json.dumps(sign_state(document, fixtures.private_key(authority))).encode()


@pytest.mark.parametrize(("record", "code"), [
    # A host cannot certify itself: certificates come from an authority key.
    (lambda: json.loads(certificate_record("rogue-host", roles=("lead_host",)))
     | {"writer": {"type": "host", "installation": "install_example", "runtime": "lead-host-1", "membership_epoch": 3,
                   "key_id": "test-lead-key-1"}}, "wrong_issuer"),
    # Another installation's authority vouches only through an agreement, and only for its own hosts.
    (lambda: certificate_record("peer-host-2", roles=("lead_host",), installation="install_peer",
                                authority="test-authority-key-1"), "unknown_key"),
    (lambda: certificate_record("x-install_peer", roles=("lead_host",)), "invalid_body"),
    (lambda: certificate_record("late-host", roles=("lead_host",), expires_at="2026-10-21T00:00:00.000Z"), "invalid_body"),
])
def test_the_trust_store_accepts_only_records_that_chain_to_an_authority(record, code) -> None:
    store = fixtures.trust_store()
    data = record()
    if isinstance(data, dict):
        data = json.dumps(data).encode()
    with pytest.raises(FrameRefused) as refused:
        store.add(data, now=fixtures.NOW)
    assert refused.value.code == code, refused.value


def test_a_session_signed_by_a_host_without_team_services_is_refused() -> None:
    store = fixtures.trust_store()
    session = json.loads((EXAMPLES / "trust" / "sessions" / "researcher-2.json").read_text())
    session["writer"] = {"type": "host", "installation": "install_example", "runtime": "worker-host-1",
                         "membership_epoch": 3, "key_id": "test-worker-key-1"}
    session["sequence"] = 5
    with pytest.raises(FrameRefused) as refused:
        store.add(json.dumps(sign_state(session, fixtures.private_key("test-worker-key-1"))).encode(), now=fixtures.NOW)
    assert (refused.value.code, refused.value.at) == ("wrong_issuer", "/writer")


def pruned_revocations(sequence: int, issued_at, revocation_epoch: int = 2) -> bytes:
    """The record that revoked the lead, written again at ``issued_at`` without the lead's entry."""

    document = json.loads((EXAMPLES / "trust" / "extra" / "lead-host-revoked-after-issue.json").read_text())
    document["sequence"], document["issued_at"] = sequence, format_timestamp(issued_at)
    document["body"]["revocation_epoch"] = revocation_epoch
    document["body"]["entries"] = [entry for entry in document["body"]["entries"] if entry["certificate_id"] != "cert_lead_host_1"]
    document["body"]["expires_at"] = format_timestamp(issued_at + timedelta(hours=6))
    return signed_state(document)


def test_an_entry_leaves_the_revocations_record_only_once_every_certificate_with_its_key_ended(caplog) -> None:
    """README, "Trust over time": an entry stays until its key_expires_at plus the replay retention; the epoch never falls.

    The lead's renewal kept the revoked key and ends after the lead's own certificate, so
    an entry that left with the lead's own end would let the renewal sign again.
    """

    store = fixtures.trust_store(add=["extra/lead-host-revoked-after-issue.json"],
                                 extra_documents=[renewed_lead_certificate(key_id="test-lead-key-1")])
    lead, renewal = (store.host_certificate("install_example", "lead-host-1", epoch) for epoch in (3, 4))
    assert lead is not None and renewal is not None and store.revoked(lead) and store.revoked(renewal)
    entry = next(item for item in json.loads((EXAMPLES / "trust" / "extra" / "lead-host-revoked-after-issue.json")
                                             .read_text())["body"]["entries"] if item["certificate_id"] == "cert_lead_host_1")
    assert parse_timestamp(entry["key_expires_at"]) == renewal.expires_at > lead.expires_at
    # A restarted host adds its stored record first, so an older copy written back to the bucket is ignored.
    assert store.add((EXAMPLES / "trust" / "revocations" / "install_example.json").read_bytes(), now=fixtures.NOW) is False
    early = lead.expires_at + wire_trust.RETENTION + SKEW
    assert store.add(pruned_revocations(9, early), now=early) is True
    assert store.revoked(renewal) and store.revoked(lead)
    assert "left out entry cert_lead_host_1" in caplog.text
    late = renewal.expires_at + wire_trust.RETENTION + SKEW
    assert store.add(pruned_revocations(10, late), now=late) is True
    assert not store.revoked(renewal) and not store.revoked(lead)
    assert store.add((EXAMPLES / "trust" / "extra" / "lead-host-revoked-after-issue.json").read_bytes(), now=late) is False
    with pytest.raises(FrameRefused) as refused:
        store.add(pruned_revocations(11, late, revocation_epoch=1), now=late)
    assert (refused.value.code, refused.value.at) == ("invalid_body", "/body/revocation_epoch")


def relabelled_certificate(runtime: str, key_id: str, public_key_of: str, epoch: int = 1) -> bytes:
    """A certificate for ``runtime`` that names ``key_id`` but holds ``public_key_of``'s public key."""

    document = json.loads(certificate_record(runtime, roles=("worker_host",), epoch=epoch))
    document["body"]["application_key"] = {"key_id": key_id, "public_key": fixtures.KEYS[public_key_of]["public_key"]}
    return signed_state({key: value for key, value in document.items() if key not in {"algorithm", "body_digest", "signature"}})


def test_a_revoked_public_key_stays_revoked_under_another_key_id_or_runtime() -> None:
    """README, "Trust over time": a key id is a label, so revoking a certificate revokes its public key everywhere."""

    relabelled = relabelled_certificate("worker-host-9", "relabelled-key-1", "test-lead-key-1")
    store = fixtures.trust_store(add=["extra/lead-host-revoked-after-issue.json"], extra_documents=[relabelled])
    certificate = store.host_certificate("install_example", "worker-host-9", 1)
    assert certificate is not None and store.revoked(certificate)
    assert not fixtures.trust_store(extra_documents=[relabelled]).revoked(certificate)
    # A join presenting the revoked public key under a new key id is refused too.
    document = join_frame(key_id="relabelled-key-2", public_key_of="test-lead-key-1")
    data = json.dumps(sign_frame(document, fixtures.private_key("test-lead-key-1"))).encode()
    refused = refusal(data, document, {"trust": {"add": ["extra/lead-host-revoked-after-issue.json"]}})
    assert (refused.code, refused.at) == ("revoked", "/body/application_key/public_key")
    fixtures.verify(data, document, trust=without_lead_host())


def test_a_rotation_to_a_public_key_another_certificate_holds_is_refused() -> None:
    document = fixtures.example_frame("host.renew", "rotate")
    document["body"]["application_key_rotation"]["key"] = {"key_id": "fresh-key-1",
                                                           "public_key": fixtures.KEYS["test-worker-key-1"]["public_key"]}
    document["body"]["application_key_rotation"] = wire_frame.sign_renew_key_proof(
        document, fixtures.private_key("test-worker-key-1"))["body"]["application_key_rotation"]
    document["idempotency_key"] = registry_key(document)
    signed = sign_frame(document, fixtures.private_key("test-lead-key-1"))
    refused = refusal(json.dumps(signed).encode(), signed)
    assert (refused.code, refused.at) == ("invalid_body", "/body/application_key_rotation/key/public_key")


def test_a_join_is_refused_for_a_listed_key_without_its_certificate_or_without_a_current_record() -> None:
    """The join's own revocation checks: a listed key id whose certificate the store never held, and the current record."""

    document = join_frame()
    data = json.dumps(sign_frame(document, fixtures.private_key("test-lead-key-1"))).encode()
    listed = json.loads((EXAMPLES / "trust" / "extra" / "lead-host-key-revoked.json").read_text())
    assert {(entry["runtime"], entry["key_id"]) for entry in listed["body"]["entries"]} >= {("lead-host-1", "test-lead-key-1")}
    store = fixtures.trust_store(remove=["certificates/lead-host-1.json", "sessions/lead.json"],
                                 add=["extra/lead-host-key-revoked.json"])
    assert store.certificates_with_key("install_example", "test-lead-key-1") == []
    refused = refusal(data, document, trust=store)
    assert (refused.code, refused.at) == ("revoked", "/issuer/key_id")
    stale = fixtures.trust_store(remove=["certificates/lead-host-1.json", "sessions/lead.json", "revocations/install_example.json"])
    refused = refusal(data, document, trust=stale)
    assert (refused.code, refused.at) == ("revocations_not_current", "/issuer/installation")


def test_revoking_a_certificate_revokes_every_certificate_of_its_runtime_with_its_key() -> None:
    store = fixtures.trust_store(add=["extra/lead-host-revoked-after-issue.json"],
                                 extra_documents=[renewed_lead_certificate(key_id="test-lead-key-1")])
    renewed = store.host_certificate("install_example", "lead-host-1", 4)
    assert renewed is not None and renewed.certificate_id != "cert_lead_host_1" and store.revoked(renewed)
    assert store.key_revoked("install_example", "lead-host-1", "test-lead-key-1")
    assert not store.key_revoked("install_example", "lead-host-2", "test-lead-key-1")
    rotated = fixtures.trust_store(add=["extra/lead-host-revoked-after-issue.json"],
                                   extra_documents=[renewed_lead_certificate(key_id="test-lead-key-2")])
    assert not rotated.revoked(rotated.host_certificate("install_example", "lead-host-1", 4))


def test_a_receiver_without_a_current_revocations_record_refuses_every_host_but_its_authority() -> None:
    frame = signed_example()
    data = json.dumps(frame).encode()
    store = fixtures.trust_store(remove=["revocations/install_example.json"])
    refused = refusal(data, frame, trust=store)
    assert (refused.code, refused.at) == ("revocations_not_current", "/issuer/installation")
    # The authority still answers, so a host whose record expired can renew and read a current one.
    reply = fixtures.example_frame("host.renew.reply", "ok")
    fixtures.verify(json.dumps(reply).encode(), reply, trust=store)
    token = fixtures.example_frame("access.resolved", "full")["authority"]
    with pytest.raises(FrameRefused) as refused_token:
        wire_frame.verify_authority_token(models.AuthorityToken.model_validate(token), token, store,
                                          valid_at=fixtures.NOW, now=fixtures.NOW)
    assert (refused_token.value.code, refused_token.value.at) == ("bad_authority", "/authority/issuer")
    # Only an expired record is as good as none, within the clock tolerance.
    ends = parse_timestamp(json.loads((EXAMPLES / "trust" / "revocations" / "install_example.json").read_text())
                           ["body"]["expires_at"])
    fixtures.verify(data, frame, {"now": format_timestamp(ends + SKEW - timedelta(milliseconds=1))})
    assert refusal(data, frame, {"now": format_timestamp(ends + SKEW)}).code == "revocations_not_current"
    fixtures.verify(data, frame, trust=fixtures.trust_store(now=ends + SKEW,
                                                            extra_documents=[fixtures.current_revocations(ends + SKEW)]),
                    context={"now": format_timestamp(ends + SKEW)})


def test_only_installation_traffic_from_the_receivers_own_authority_needs_no_current_record() -> None:
    """README, "Who sent it", step 4: the exception covers join and renewal replies, not every frame of an authority host."""

    store = fixtures.trust_store(remove=["revocations/install_example.json"])
    authority, = store.certificates_with_key("install_example", "test-authority-host-key-1")
    store.require_current_revocations(authority, fixtures.NOW, at="/issuer/installation", installation_traffic=True)
    with pytest.raises(FrameRefused) as refused:
        store.require_current_revocations(authority, fixtures.NOW, at="/issuer/installation")
    assert (refused.value.code, refused.value.at) == ("revocations_not_current", "/issuer/installation")
    # Another installation's host in the authority role gets no exception, even for installation traffic.
    peer_store = fixtures.trust_store(remove=["revocations/install_peer.json"])
    peer_host, = peer_store.certificates_with_key("install_peer", "test-peer-lead-key-1")
    peer_authority = dataclasses.replace(peer_host, roles=frozenset({"installation_authority"}))
    with pytest.raises(FrameRefused) as refused:
        peer_store.require_current_revocations(peer_authority, fixtures.NOW, at="/issuer/installation",
                                               installation_traffic=True)
    assert refused.value.code == "revocations_not_current"


def test_a_frame_from_another_installation_needs_a_current_record_of_that_installation() -> None:
    frame = fixtures.example_frame("task.stop", "from-peer")
    data = json.dumps(frame).encode()
    fixtures.verify(data, frame)
    refused = refusal(data, frame, trust=fixtures.trust_store(remove=["revocations/install_peer.json"]))
    assert (refused.code, refused.at) == ("revocations_not_current", "/issuer/installation")


def test_a_temporary_refusal_is_no_dead_letter_reason() -> None:
    """README, "Who sent it" and "Dead letters": a receiver waits for a current record and sets nothing aside for it."""

    assert kinds.TEMPORARY_REFUSALS == frozenset({"revocations_not_current"})
    reasons = set(json.loads((CONTRACT / "schemas/bodies/dlq.notice.schema.json").read_text())["properties"]["reason"]["enum"])
    assert set(kinds.VERIFICATION_REFUSALS) - kinds.TEMPORARY_REFUSALS <= reasons
    assert not reasons & kinds.TEMPORARY_REFUSALS


def test_an_old_format_message_found_at_the_upgrade_has_its_own_dead_letter_reason() -> None:
    """README, "Dead letters": upgrade_old_format is no frame, unlike upgrade_drain's protocol 1 frames."""

    notice = fixtures.example_frame("dlq.notice", "upgrade-old-format")
    body = models.DlqNoticeBody.model_validate(notice["body"])
    assert body.reason == "upgrade_old_format"
    assert "claimed" not in notice["body"] and "pointer" not in notice["body"]
    reasons = json.loads((CONTRACT / "schemas/bodies/dlq.notice.schema.json").read_text())["properties"]["reason"]
    assert {"upgrade_drain", "upgrade_old_format"} <= set(reasons["enum"])
    assert "upgrade_old_format (a message in the format before protocol 1" in reasons["description"]
    readme = " ".join((CONTRACT / "README.md").read_text(encoding="utf-8").split())
    for text in ("**Two upgrade reasons.**", "- `upgrade_drain`: a protocol 1 frame",
                 "- `upgrade_old_format`: a message in the format used before protocol 1",
                 "the upgrade checks that the dead-letter stream has room",
                 "registry body rules refuse a `claimed` or a `pointer` with this reason"):
        assert text in readme
    with pytest.raises(ValidationError):
        models.DlqNoticeBody.model_validate(dict(notice["body"], reason="upgrade_old"))
    # The old work stream's name comes from the operator's subject prefix, which has no length cap.
    long_name = "TEAM_" + "A" * 245 + "_WORK"
    models.DlqNoticeBody.model_validate(dict(notice["body"], original=dict(notice["body"]["original"], stream=long_name)))


def test_the_revocations_record_is_never_forgotten() -> None:
    store = fixtures.trust_store()
    store.forget(forgotten_from("certificate") + timedelta(days=4000))
    assert store.held()["revocations"] == 2
    assert store.add((EXAMPLES / "trust" / "revocations" / "install_example.json").read_bytes(), now=fixtures.NOW) is False


def test_a_record_sequence_reused_for_other_content_is_refused() -> None:
    store = fixtures.trust_store()
    session = json.loads((EXAMPLES / "trust" / "sessions" / "lead.json").read_text())
    assert store.add(json.dumps(session).encode(), now=fixtures.NOW) is False  # the same record again
    session["body"]["ends_at"] = "2026-10-22T05:00:00.000Z"
    with pytest.raises(FrameRefused) as refused:
        store.add(json.dumps(sign_state(session, fixtures.private_key("test-services-key-1"))).encode(), now=fixtures.NOW)
    assert (refused.value.code, refused.value.at) == ("replayed", "/sequence")


def test_a_revocation_that_arrives_later_still_stops_queued_frames() -> None:
    """Recheck the same store after an update; a preloaded revocation cannot prove cache invalidation."""

    frame = signed_example()
    data = json.dumps(frame).encode()
    store = fixtures.trust_store()
    fixtures.verify(data, frame, trust=store)
    store.add((EXAMPLES / "trust" / "extra" / "lead-host-revoked-after-issue.json").read_bytes(), now=fixtures.NOW)
    assert refusal(data, frame, trust=store).code == "revoked"


def test_agreements_come_only_from_the_receivers_own_authority_and_carry_durable_kinds() -> None:
    agreement = json.loads((EXAMPLES / "trust" / "agreements" / "install_peer.json").read_text())
    agreement["sequence"] = 2
    agreement["body"]["kinds"] = ["task.stop", "agent.pause"]
    store = fixtures.trust_store()
    with pytest.raises(FrameRefused) as refused:
        store.add(json.dumps(sign_state(agreement, fixtures.private_key("test-authority-key-1"))).encode(), now=fixtures.NOW)
    assert (refused.value.code, refused.value.at) == ("invalid_body", "/body/kinds/1")
    forged = dict(agreement, writer={"type": "authority", "installation": "install_peer", "key_id": "test-peer-authority-key-1"})
    forged["body"] = dict(agreement["body"], kinds=["task.stop"])
    with pytest.raises(FrameRefused) as refused:
        store.add(json.dumps(sign_state(forged, fixtures.private_key("test-peer-authority-key-1"))).encode(), now=fixtures.NOW)
    assert refused.value.code == "wrong_issuer"


def test_a_host_that_joins_later_is_trusted_once_its_certificate_arrives() -> None:
    """New hosts need no change on existing receivers: their certificate and sessions are enough."""

    store = fixtures.trust_store()
    frame = signed_example()
    frame["issuer"] = {"installation": "install_example", "team": "team_example", "runtime": "lead-host-2",
                       "membership_epoch": 1, "revocation_epoch": 1, "key_id": "test-gateway-key-1"}
    frame["subject"] = "ua.v1.team_example.lead-host-2.work.control.researcher-2"
    data = json.dumps(sign_frame(frame, fixtures.private_key("test-gateway-key-1"))).encode()
    assert refusal(data, frame, trust=store).code == "unknown_key"
    store.add(certificate_record("lead-host-2", roles=("lead_host",), key_id="test-gateway-key-1"), now=fixtures.NOW)
    assert fixtures.verify(data, frame, trust=store).certificate.runtime == "lead-host-2"


# Trust records that end: the example record and the body field that says when.
ENDING_RECORDS = {"certificate": ("certificates/lead-host-1.json", "expires_at"),
                  "agent_session": ("sessions/lead.json", "ends_at"),
                  "agreement": ("agreements/install_peer.json", "expires_at"),
                  "revocations": ("revocations/install_example.json", "expires_at")}
# Those a receiver forgets once nothing can still need them; never the revocations record.
FORGOTTEN_RECORDS = sorted(set(ENDING_RECORDS) - {"revocations"})
RETENTION = timedelta(seconds=kinds.REPLAY_LEDGER_RETENTION_SECONDS)


def lifetime(record: str) -> timedelta:
    return timedelta(seconds=kinds.STATE_RECORDS[record].max_lifetime_seconds)


def trust_example(record: str) -> dict:
    return json.loads((EXAMPLES / "trust" / ENDING_RECORDS[record][0]).read_text())


def ending(record: str, after: timedelta) -> bytes:
    """The example ``record`` written again (a higher sequence) to end ``after`` it is written."""

    document = trust_example(record)
    end = parse_timestamp(document["issued_at"]) + after
    text = end.strftime("%Y-%m-%dT%H:%M:%S.") + f"{end.microsecond // 1000:03d}Z"
    document["body"][ENDING_RECORDS[record][1]] = text
    if "expires_at" in document:
        document["expires_at"] = text
    document["sequence"] += 1
    return json.dumps(sign_state(document, fixtures.private_key(document["writer"]["key_id"]))).encode()


def forgotten_from(record: str) -> object:
    """When the example ``record`` is forgotten: its newest version's writing plus its lifetime, retention and tolerance.

    A certificate is kept an agent session's lifetime and the tolerance longer, for sessions it signed.
    """

    reach = lifetime("agent_session") + SKEW if record == "certificate" else timedelta()
    return parse_timestamp(trust_example(record)["issued_at"]) + lifetime(record) + RETENTION + SKEW + reach


@pytest.mark.parametrize("record", sorted(ENDING_RECORDS))
def test_a_trust_record_ends_within_its_longest_lifetime(record: str) -> None:
    assert fixtures.trust_store().add(ending(record, lifetime(record)), now=fixtures.NOW) is True
    with pytest.raises(FrameRefused) as refused:
        fixtures.trust_store().add(ending(record, lifetime(record) + timedelta(milliseconds=1)), now=fixtures.NOW)
    assert (refused.value.code, refused.value.at) == ("invalid_body", f"/body/{ENDING_RECORDS[record][1]}")


@pytest.mark.parametrize("record", FORGOTTEN_RECORDS)
def test_a_trust_record_is_forgotten_when_nothing_can_still_need_it_and_does_not_come_back(record: str) -> None:
    store = fixtures.trust_store()
    held = store.held()
    assert held == {"agreement": 1, "certificate": 9, "revocations": 2, "agent_session": 4}
    store.forget(forgotten_from(record) - timedelta(milliseconds=1))
    assert store.held().get(record, 0) >= 1
    lookups = {"certificate": lambda: store.host_certificate("install_example", "lead-host-1", 3),
               "agent_session": lambda: store.agent_session("install_example", "team_example", "s-lead-1"),
               "agreement": lambda: store.agreement("install_peer")}
    assert lookups[record]() is not None
    forgotten = store.forget(forgotten_from(record))
    assert forgotten >= 1 and lookups[record]() is None
    # The record, and any version of it written no later, is ignored from now on.
    assert store.add((EXAMPLES / "trust" / ENDING_RECORDS[record][0]).read_bytes(), now=fixtures.NOW) is False
    assert lookups[record]() is None
    assert store.held()["revocations"] == 2


def test_forgetting_needs_a_newer_version_to_be_forgotten_too() -> None:
    """A renewal moves the moment a record is forgotten: it is measured from the newest version held."""

    store = fixtures.trust_store()
    renewed = trust_example("agent_session")
    renewed["sequence"] += 1
    later = parse_timestamp(renewed["issued_at"]) + timedelta(days=3)
    renewed["issued_at"] = later.strftime("%Y-%m-%dT%H:%M:%S.000Z")
    renewed["body"]["ends_at"] = (later + timedelta(hours=1)).strftime("%Y-%m-%dT%H:%M:%S.000Z")
    assert store.add(json.dumps(sign_state(renewed, fixtures.private_key(renewed["writer"]["key_id"]))).encode(), now=later)
    store.forget(forgotten_from("agent_session"))
    assert store.agent_session("install_example", "team_example", "s-lead-1") is not None
    store.forget(forgotten_from("agent_session") + timedelta(days=3))
    assert store.agent_session("install_example", "team_example", "s-lead-1") is None


def test_forgetting_keeps_a_replacement_whose_replaced_certificate_arrives_later() -> None:
    """The renewal that arrives first still ends the old certificate's overlap once the old one is added."""

    store = fixtures.trust_store(remove=["certificates/lead-host-1.json"])
    store.add(renewed_lead_certificate(issued_at="2026-10-22T04:20:00.000Z"), now=fixtures.NOW)
    store.forget(fixtures.NOW)
    store.add((EXAMPLES / "trust/certificates/lead-host-1.json").read_bytes(), now=fixtures.NOW)
    pause = fixtures.example_frame("agent.pause")
    refused = refusal(json.dumps(pause).encode(), pause, trust=store)
    assert (refused.code, refused.at) == ("unknown_key", "/issued_at")


@pytest.mark.parametrize(("record", "key"), [("certificate", "/body/application_key/public_key"),
                                             ("agreement", "/body/authority_keys/0/public_key")])
@pytest.mark.parametrize("change", ["respelled", "small-order"])
def test_a_trust_record_with_a_public_key_spelled_another_way_or_of_small_order_is_refused(
        record: str, key: str, change: str) -> None:
    """The same bytes with an unused low bit set, which the schema's pattern allows, or the identity point."""

    document = trust_example(record)
    holder = document["body"]["application_key"] if record == "certificate" else document["body"]["authority_keys"][0]
    alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_"
    holder["public_key"] = (holder["public_key"][:-1] + alphabet[alphabet.index(holder["public_key"][-1]) ^ 1]
                            if change == "respelled" else IDENTITY_KEY)
    document["sequence"] += 1
    with pytest.raises(FrameRefused) as refused:
        fixtures.trust_store().add(json.dumps(sign_state(document, fixtures.private_key(document["writer"]["key_id"]))).encode(), now=fixtures.NOW)
    assert (refused.value.code, refused.value.at) == ("invalid_body", key)


def test_a_revoked_certificate_is_never_forgotten_so_its_key_cannot_join_again() -> None:
    store = fixtures.trust_store(add=["extra/lead-host-revoked-after-issue.json"])
    later = forgotten_from("certificate") + timedelta(days=400)
    store.forget(later)
    assert store.host_certificate("install_example", "lead-host-1", 3) is not None
    assert store.host_certificate("install_example", "worker-host-1", 3) is None
    join = fixtures.example_frame("host.join", "full")
    join["issuer"]["key_id"] = "test-lead-key-1"
    join["body"]["application_key"] = {"key_id": "test-lead-key-1", "public_key": fixtures.KEYS["test-lead-key-1"]["public_key"]}
    join["issued_at"], join["expires_at"] = (format_timestamp(later), format_timestamp(later + timedelta(seconds=30)))
    join["idempotency_key"] = expected_idempotency_key(join, kinds.KINDS["host.join"], False, None)
    data = json.dumps(sign_frame(join, fixtures.private_key("test-lead-key-1"))).encode()
    refused = refusal(data, join, {"now": format_timestamp(later)}, trust=store)
    assert (refused.code, refused.at) == ("revoked", "/issuer/key_id")
    # Read again from the bucket after forgetting, it is still taken back.
    reloaded = fixtures.trust_store(add=["extra/lead-host-revoked-after-issue.json"], remove=["certificates/lead-host-1.json"])
    reloaded.forget(later)
    assert reloaded.add((EXAMPLES / "trust/certificates/lead-host-1.json").read_bytes(), now=later) is True


def test_a_trust_record_dated_ahead_of_the_receivers_clock_is_refused() -> None:
    """Its longest lifetime counts from when it was written, so that time has come."""

    written = parse_timestamp("2026-10-22T00:00:00.000Z")
    record = certificate_record("ahead-host", roles=("lead_host",))
    assert fixtures.trust_store().add(record, now=written - SKEW) is True
    with pytest.raises(FrameRefused) as refused:
        fixtures.trust_store().add(record, now=written - SKEW - timedelta(milliseconds=1))
    assert (refused.value.code, refused.value.at) == ("not_yet_valid", "/issued_at")


def test_forgetting_drops_the_replacements_of_forgotten_certificates() -> None:
    store = fixtures.trust_store(extra_documents=[renewed_lead_certificate(issued_at="2026-10-22T04:20:00.000Z")])
    assert store._replacements  # noqa: SLF001 - what forget must shrink
    store.forget(forgotten_from("certificate") + timedelta(days=1))
    assert store.host_certificate("install_example", "lead-host-1", 4) is None
    assert not store._replacements  # noqa: SLF001


def test_forgetting_and_adding_need_an_aware_time() -> None:
    with pytest.raises(ValueError, match="time zone"):
        fixtures.trust_store().forget(fixtures.NOW.replace(tzinfo=None))
    with pytest.raises(ValueError, match="time zone"):
        fixtures.trust_store().add(certificate_record("naive-host", roles=("lead_host",)), now=fixtures.NOW.replace(tzinfo=None))


# -- frame rules ----------------------------------------------------------------------------------------

@pytest.mark.parametrize("kind", ["task.stop", "agent.pause", "agent.pause.reply"])
def test_omission_is_preserved_and_explicit_null_is_rejected(kind: str) -> None:
    frame = signed_example(kind)
    model, _shape = body_model(kind)
    field = "message" if kind.endswith(".reply") else "reason"
    if kind.endswith(".reply"):
        frame["body"] = {"outcome": "agent_exiting"}
    frame["body"].pop(field, None)
    validated = model.validate_python(frame["body"])
    assert model.dump_python(validated, mode="json") == frame["body"]
    validator(body_schema_file(kind)).validate(frame["body"])
    frame["body"][field] = None
    assert not validator(body_schema_file(kind)).is_valid(frame["body"])
    refused = refusal(fixtures.resign(frame), frame)
    assert (refused.code, refused.at) == ("invalid_body", f"/body/{field}")


def test_frame_omission_is_preserved_and_null_is_not_an_absent_value() -> None:
    document = signed_example()
    assert models.Frame.model_validate(document).model_dump(mode="json") == document
    for field in ("authority", "not_before", "causation_id"):
        invalid = dict(document, **{field: None})
        with pytest.raises(ValidationError):
            models.Frame.model_validate(invalid)
        refused = refusal(fixtures.resign(invalid), invalid)
        assert (refused.code, refused.at) == ("malformed", f"/{field}")


@pytest.mark.parametrize("data", [
    b'{"nested":' + b'[' * 1500 + b'0' + b']' * 1500 + b'}',
    b'{"integer":' + b'1' * 5000 + b'}',
    b'{"text":"\\ud800"}',
])
def test_hostile_json_is_refused_before_key_lookup(data: bytes) -> None:
    assert refusal(data, signed_example(), trust=TrustStore("install_example", [], partition_count=96)).code == "malformed"


def test_str_naive_times_and_foreign_trust_stores_are_programming_errors() -> None:
    frame = signed_example()
    data = json.dumps(frame).encode()
    receiver = fixtures.default_receiver(frame)
    arguments = dict(trust=fixtures.trust_store(), receiver=receiver, arrived_on=frame["subject"], now=fixtures.NOW,
                     replay=fixtures.replay_holding())
    with pytest.raises(TypeError):
        verify_frame(data.decode(), **arguments)
    with pytest.raises(ValueError, match="time zone"):
        verify_frame(data, **dict(arguments, now=fixtures.NOW.replace(tzinfo=None)))
    with pytest.raises(ValueError, match="installation"):
        verify_frame(data, **dict(arguments, trust=TrustStore("install_peer", [], partition_count=96)))
    assert verify_frame(bytearray(data), **arguments).frame.message_id == frame["message_id"]


def test_nesting_limit_counts_containers_but_not_escaped_string_content() -> None:
    depth = kinds.MAX_NESTING_DEPTH - 1  # the root object is a container too
    at_limit = b'{"nested":' + b'[' * depth + b'0' + b']' * depth + b'}'
    canonical.parse(at_limit)
    canonical.canonical_bytes(canonical.parse(at_limit))
    with pytest.raises(CanonicalJsonError):
        canonical.parse(b'{"nested":[' + at_limit + b']}')
    brackets_in_string = {"text": '[{"quoted": "escaped\\\"text"}]' * 100}
    assert canonical.parse(json.dumps(brackets_in_string)) == brackets_in_string


@pytest.mark.parametrize("field", ["issued_at", "expires_at", "not_before"])
def test_impossible_calendar_times_are_malformed_before_authentication(field: str) -> None:
    frame = signed_example()
    frame[field] = "2026-02-30T04:30:00.000Z"
    refused = refusal(fixtures.resign(frame), frame, trust=TrustStore("install_example", [], partition_count=96))
    assert (refused.code, refused.at) == ("malformed", f"/{field}")


@pytest.mark.parametrize("kind", ["task.stop", "agent.pause", "agent.pause.reply"])
def test_the_clock_tolerance_applies_at_both_ends_of_the_lifetime(kind: str) -> None:
    frame = signed_example(kind)
    issued_at = parse_timestamp(frame["issued_at"])
    frame["expires_at"] = "9999-12-31T23:59:59.999Z"
    data = fixtures.resign(frame)
    limit = timedelta(seconds=kinds.KINDS[kind.removesuffix(".reply")].expiry_seconds)
    millisecond = timedelta(milliseconds=1)

    def at(moment):
        return {"now": wire_frame.format_timestamp(moment)}

    def current(moment):
        """The receiver at ``moment`` holds a revocations record current then (README, "Trust over time")."""

        return fixtures.trust_store(now=moment, extra_documents=[fixtures.current_revocations(moment)])

    late = issued_at + limit + SKEW
    fixtures.verify(data, frame, at(late - millisecond), trust=current(late - millisecond))
    assert refusal(data, frame, at(late), trust=current(late)).code == "expired"
    fixtures.verify(data, frame, at(issued_at - SKEW))
    assert refusal(data, frame, at(issued_at - SKEW - millisecond)).code == "not_yet_valid"


def test_the_senders_own_expiry_counts_before_the_kinds_lifetime() -> None:
    frame = signed_example()
    frame["expires_at"] = "2026-10-22T04:31:00.000Z"
    data = fixtures.resign(frame)
    fixtures.verify(data, frame, {"now": "2026-10-22T04:31:07.999Z"})
    refused = refusal(data, frame, {"now": "2026-10-22T04:31:08.000Z"})
    assert (refused.code, refused.at) == ("expired", "/expires_at")


def test_timestamp_extremes_do_not_overflow_lifetime_checks() -> None:
    latest = parse_timestamp("9999-12-31T23:59:59.999Z")
    store = fixtures.trust_store(extra_documents=[certificate_record(
        "far-host", roles=("lead_host",), issued_at="9999-10-02T23:59:59.999Z", expires_at="9999-12-31T23:59:59.999Z"),
        fixtures.current_revocations(latest)], now=latest)
    frame = signed_example()
    frame["issuer"] = {"installation": "install_example", "team": "team_example", "runtime": "far-host", "membership_epoch": 1,
                       "revocation_epoch": 1, "key_id": "test-worker-key-1"}
    frame["subject"] = "ua.v1.team_example.far-host.work.control.researcher-2"
    frame["issued_at"] = "9999-12-31T23:59:59.998Z"
    frame["expires_at"] = "9999-12-31T23:59:59.999Z"
    data = json.dumps(sign_frame(frame, fixtures.private_key("test-worker-key-1"))).encode()
    fixtures.verify(data, frame, {"now": frame["issued_at"]}, trust=store)


def test_stop_key_preserves_id_boundaries_and_accepts_maximum_ids() -> None:
    assert idempotency_key("task.stop", "a:b", "c") != idempotency_key("task.stop", "a", "b:c")
    assert idempotency_key("task.stop", "a", "b") == idempotency_key("task.stop", "a", "b")
    frame = signed_example()
    frame["body"].update(task_id="a" * 128, stop_id="b" * 128)
    frame["idempotency_key"] = idempotency_key("task.stop", frame["body"]["task_id"], frame["body"]["stop_id"])
    assert len(frame["idempotency_key"]) <= 128
    fixtures.verify(fixtures.resign(frame), frame)


def test_keys_stay_within_128_characters_for_maximum_ids_and_the_longest_kind() -> None:
    longest = max([*REGISTRY["kinds"], *(f"{name}.reply" for name in REGISTRY["kinds"])], key=len)
    assert len(idempotency_key(longest, "a" * 128, 2**53 - 1, None)) <= 128
    assert len(idempotency_key("k" * 80 + ".a.b", "x")) == 128


@pytest.mark.parametrize(("mutation", "code"), [
    ("recipient", "wrong_audience"), ("request", "wrong_issuer"), ("arrival", "subject_mismatch"), ("kind", "wrong_sender"),
    ("inbox", "subject_mismatch"),
])
def test_reply_inboxes_bind_the_destination_request_and_kind(mutation: str, code: str) -> None:
    frame = signed_example("agent.pause.reply")
    context: dict = {"answering": "agent.pause/basic.json"}
    if mutation == "recipient":
        frame["audience"]["runtime"] = "another-host"
        context["receiver"] = {"runtime": "lead-host-1"}
    elif mutation == "request":
        frame.pop("causation_id")
    elif mutation == "arrival":
        context["arrived_on"] = frame["subject"] + ".another"
    elif mutation == "kind":
        frame["kind"] = "agent.pause"
    else:
        frame["subject"] = "_INBOX.another-host.pause_1"
    assert refusal(fixtures.resign(frame), frame, context).code == code


def test_known_kind_cannot_be_carried_by_another_delivery_class() -> None:
    frame = signed_example()
    frame["subject"] = "ua.v1.team_example.lead-host-1.evt.skills_changed"
    assert refusal(fixtures.resign(frame), frame).code == "subject_mismatch"


def test_matching_nats_headers_are_accepted() -> None:
    frame = signed_example()
    headers = {"UA-Kind": frame["kind"], "UA-Id": frame["message_id"], "Nats-Msg-Id": frame["idempotency_key"],
               "traceparent": "00-0af7651916cd43dd8448eb211c80319c-b7ad6b7169203331-01"}
    fixtures.verify(json.dumps(frame).encode(), frame, {"headers": headers})


def test_verification_reports_the_admission_record_and_records_nothing() -> None:
    frame = signed_example()
    data = json.dumps(frame).encode()
    seen = []

    def replay(key):
        seen.append(key)
        return None

    verified = verify_frame(data, trust=fixtures.trust_store(), receiver=fixtures.default_receiver(frame),
                            arrived_on=frame["subject"], now=fixtures.NOW, replay=replay)
    assert seen == [verified.replay_key] and verified.frame_digest == wire_frame.frame_digest(frame)
    # The same frame redelivered is not a replay; other content under the same key is.
    fixtures.verify(data, frame, {"replay": {"digest": verified.frame_digest}})
    assert refusal(data, frame, {"replay": {"digest": "B" * 43}}).code == "replayed"


def test_an_authority_token_binds_to_the_root_task_the_handler_holds() -> None:
    frame = fixtures.example_frame("task.stop", "for-person")
    verified = fixtures.verify(json.dumps(frame).encode(), frame)
    assert verified.authority is not None and verified.authority.certificate.runtime == "gateway-1"
    verified.authority.require_bound_to("root_task", "task_root_7f")
    with pytest.raises(FrameRefused) as refused:
        verified.authority.require_bound_to("root_task", "task_other")
    assert (refused.value.code, refused.value.at) == ("bad_authority", "/authority/bound_to")


def test_a_kind_that_requires_authority_refuses_frames_without_it(monkeypatch) -> None:
    frame = signed_example()
    monkeypatch.setitem(kinds.KINDS, "task.stop", dataclasses.replace(kinds.KINDS["task.stop"], authority="required"))
    refused = refusal(json.dumps(frame).encode(), frame)
    assert (refused.code, refused.at) == ("bad_authority", "/authority")


def test_asyncapi_accepts_complete_frames_and_references_reply_channel_messages() -> None:
    document = json.loads((CONTRACT / "generated/asyncapi.json").read_text())
    location = "https://universal-agents.local/contracts/messages/v1/generated/asyncapi.json"
    resources = SCHEMAS.with_resource(location, DRAFT202012.create_resource(document))
    for path in valid_examples():
        frame = json.loads(path.read_text())
        if frame["protocol"] != kinds.PROTOCOL:
            continue  # newer-minor pruning is a receiver rule, not a strict schema rule
        key = frame["kind"].replace(".", "_")
        payload = ContractValidator({"$ref": f"{location}#/components/messages/{key}/payload"}, registry=resources)
        payload.validate(frame)
        assert not payload.is_valid(frame["body"])
        invalid = copy.deepcopy(frame)
        invalid["body"]["unknown"] = True
        assert not payload.is_valid(invalid)
    for operation in document["operations"].values():
        if "reply" in operation:
            reply = operation["reply"]
            channel_path = reply["channel"]["$ref"]
            channel_name = channel_path.removeprefix("#/channels/")
            assert channel_name in document["channels"]
            for message in reply["messages"]:
                assert message["$ref"].startswith(channel_path + "/messages/")


def test_delivery_advisories_contract_rules_and_permissions() -> None:
    """F1: transport.yaml delivery_advisories rules and generated per-role pull/ack permissions."""

    adv = TRANSPORT["delivery_advisories"]
    assert adv["stream"] == "UA1_DLQ_ADVISORY_{team}"
    assert adv["subject_prefix"] == "$JS.EVENT.ADVISORY.CONSUMER.MAX_DELIVERIES"
    assert adv["retention"] == "workqueue" and adv["discard"] == "new"
    assert adv["max_age_seconds"] >= max(
        TRANSPORT["streams"][s]["max_age_seconds"] for s in TRANSPORT["classes"]["durable"]["streams"]
    )

    ts_perms = json.loads((CONTRACT / "generated/permissions/team_services.json").read_text())["publish"]
    auth_perms = json.loads((CONTRACT / "generated/permissions/installation_authority.json").read_text())["publish"]
    worker_perms = json.loads((CONTRACT / "generated/permissions/worker_host.json").read_text())["publish"]
    for grant in (
        "$JS.API.CONSUMER.INFO.UA1_DLQ_ADVISORY_{team}.adv_team~{team}",
        "$JS.API.CONSUMER.MSG.NEXT.UA1_DLQ_ADVISORY_{team}.adv_team~{team}",
        "$JS.ACK.UA1_DLQ_ADVISORY_{team}.adv_team~{team}.>",
        "$JS.API.STREAM.INFO.UA1_TEAM_WORK_{team}",
    ):
        assert grant in ts_perms
        assert grant not in worker_perms
    # C26: team_services gets read-only STREAM.INFO on UA1_TEAM_WORK_{team} for near-expiry warnings,
    # never message reads, deletes, or consumer listing on its own inbox stream.
    for forbidden in (
        "$JS.API.STREAM.MSG.GET.UA1_TEAM_WORK_{team}",
        "$JS.API.STREAM.MSG.DELETE.UA1_TEAM_WORK_{team}",
        "$JS.API.CONSUMER.LIST.UA1_TEAM_WORK_{team}",
    ):
        assert forbidden not in ts_perms
    # C28: advisory consumers use unlimited deliveries (-1) so transient failures retry instead of stranding.
    for consumer_spec in adv["consumers"].values():
        assert consumer_spec["max_deliveries"] == -1
    # Installation authority pulls adv_auth~{team} via account-wide TOPOLOGY_OWNER_GRANTS (no per-team $JS.* lines).
    for grant in (
        "$JS.API.CONSUMER.INFO.*.*",
        "$JS.API.CONSUMER.MSG.NEXT.*.*",
        "$JS.ACK.*.*.>",
    ):
        assert grant in auth_perms
        assert grant not in ts_perms
        assert grant not in worker_perms
    for grant in (
        "$JS.API.CONSUMER.INFO.UA1_DLQ_ADVISORY_{team}.adv_auth~{team}",
        "$JS.API.CONSUMER.MSG.NEXT.UA1_DLQ_ADVISORY_{team}.adv_auth~{team}",
        "$JS.ACK.UA1_DLQ_ADVISORY_{team}.adv_auth~{team}.>",
    ):
        assert grant not in ts_perms
        assert grant not in worker_perms

    registry = EXPORT.load_yaml("registry.yaml")
    for change, problem in (
        (lambda t: t["delivery_advisories"].update(retention="limits"), "retention is workqueue"),
        (lambda t: t["delivery_advisories"].update(discard="old"), "discard is new"),
        (lambda t: t["delivery_advisories"].update(max_age_seconds=60), "at least the durable work streams"),
        (lambda t: t["delivery_advisories"]["consumers"]["team_services"].update(max_deliveries=20),
         "max_deliveries is -1"),
        (lambda t: t["delivery_advisories"]["consumers"]["installation_authority"]["streams"].append("UA1_POOL_WORK_{team}"),
         "must be disjoint"),
        (lambda t: t["delivery_advisories"]["consumers"]["team_services"]["streams"].remove("UA1_EDGE_WORK_{team}"),
         "must cover every durable work stream"),
    ):
        mutated = copy.deepcopy(TRANSPORT)
        change(mutated)
        with pytest.raises(EXPORT.ContractError, match=re.escape(problem)):
            EXPORT.check_delivery_advisories(registry, mutated)

    # F3 / CRIT-2: dlq.notice schema constrains original.subject and release to identifiers (no free text).
    dlq_schema = json.loads((CONTRACT / "schemas/bodies/dlq.notice.schema.json").read_text())
    assert "pattern" in dlq_schema["properties"]["original"]["properties"]["subject"]
    assert "pattern" in dlq_schema["properties"]["release"]


def test_reply_error_refs_inline_to_valid_closed_error_objects() -> None:
    """D3 + C07 + C42: enforce the reply-error deduplication invariants across all reply schemas:
    (a) every shared reply_error_* $def in common.schema.json is a closed error object with no
        downward references outside common.schema.json and is used by at least 2 reply schemas;
    (b) no inline reply variant duplicates a shared reply_error_* $def;
    (c) every reply schema's resolved outcome set matches KINDS[kind].reply_errors.
    (Exact inline-expansion equivalence with 953a290c was proven once during the Phase 1.1 cutover.)"""

    schemas = loaded_schemas()
    common = schemas["common.schema.json"]
    reply_error_defs = {
        name: spec
        for name, spec in common["$defs"].items()
        if name.startswith("reply_error_")
    }
    assert len(reply_error_defs) >= 30

    def _walk_refs(node: object) -> list[str]:
        found: list[str] = []
        if isinstance(node, dict):
            ref = node.get("$ref")
            if isinstance(ref, str):
                found.append(ref)
            for value in node.values():
                found.extend(_walk_refs(value))
        elif isinstance(node, list):
            for item in node:
                found.extend(_walk_refs(item))
        return found

    def _rewrite_local_refs(node: object) -> object:
        if isinstance(node, dict):
            out = {}
            for key, value in node.items():
                if key == "$ref" and isinstance(value, str) and value.startswith("#/$defs/"):
                    out[key] = "../common.schema.json" + value
                else:
                    out[key] = _rewrite_local_refs(value)
            return out
        if isinstance(node, list):
            return [_rewrite_local_refs(item) for item in node]
        return node

    canonical_shared: dict[str, str] = {}
    for def_name, spec in reply_error_defs.items():
        assert spec.get("type") == "object", def_name
        assert spec.get("additionalProperties") is False, def_name
        assert "outcome" in spec.get("required", []), def_name
        assert isinstance(spec["properties"]["outcome"].get("const"), str), def_name
        for ref in _walk_refs(spec):
            assert ref.startswith("#/$defs/"), f"{def_name} must not point outside common.schema.json: {ref}"
        canon = json.dumps(_rewrite_local_refs(spec), sort_keys=True)
        assert canon not in canonical_shared, f"{def_name} duplicates {canonical_shared[canon]}"
        canonical_shared[canon] = def_name

    def_use_counts: dict[str, int] = {name: 0 for name in reply_error_defs}
    inlined_ref_count = 0
    for kind_name, entry in REGISTRY["kinds"].items():
        if "reply" not in entry:
            continue
        reply_file = entry["reply"]["body"]
        reply_doc = schemas[reply_file]
        inlined_variants = []
        for variant in reply_doc["oneOf"]:
            ref = variant.get("$ref")
            if isinstance(ref, str) and ref.startswith("../common.schema.json#/$defs/reply_error_"):
                def_name = ref.rsplit("/", 1)[-1]
                assert def_name in reply_error_defs
                def_use_counts[def_name] += 1
                inlined_variants.append(copy.deepcopy(reply_error_defs[def_name]))
                inlined_ref_count += 1
            else:
                inline_canon = json.dumps(variant, sort_keys=True)
                assert inline_canon not in canonical_shared, (
                    f"{reply_file}: inline variant duplicates shared common.schema.json#/$defs/"
                    f"{canonical_shared[inline_canon]}; use $ref instead"
                )
                inlined_variants.append(variant)
        outcomes = [v["properties"]["outcome"]["const"] for v in inlined_variants]
        assert len(outcomes) == len(set(outcomes)), f"{kind_name}: duplicate outcome after inlining"
        assert set(outcomes) - {"ok"} == set(kinds.KINDS[kind_name].reply_errors)
    assert inlined_ref_count >= 550
    underused = {name: count for name, count in def_use_counts.items() if count < 2}
    assert underused == {}, f"Shared reply_error_* defs must be used by at least 2 reply schemas: {underused}"


def test_every_generated_wire_model_and_adapter_rebuilds_cleanly() -> None:
    """Phase 1.1 + C08 + C41 + C42 + C43: every WireModel subclass uses defer_build without a
    custom __init__ slowdown, every adapter in KINDS and STATE_RECORDS is a LazyTypeAdapter
    satisfying WireValidator (and safe under copy/deepcopy), and every model and adapter builds."""

    from custom_messages.wire.spec import WireValidator

    assert models.Frame.__pydantic_custom_init__ is False
    assert models.ReplyErrorNotAllowed.__pydantic_custom_init__ is False
    # C43: copying a KindSpec or LazyTypeAdapter must not recurse via __getattr__.
    assert copy.copy(kinds.KINDS["task.request"].body_model) is not None
    assert copy.deepcopy(kinds.KINDS["task.request"]) is not None

    def _all_subclasses(cls: type) -> list[type]:
        seen: list[type] = []
        for sub in cls.__subclasses__():
            seen.append(sub)
            seen.extend(_all_subclasses(sub))
        return seen

    subclasses = _all_subclasses(models.WireModel)
    assert len(subclasses) >= 700
    for sub in subclasses:
        assert sub.__pydantic_custom_init__ is False, f"{sub.__name__} must not enable custom __init__"
        sub.model_rebuild(force=True)
        assert sub.__pydantic_complete__, f"{sub.__name__} failed to complete model_rebuild"

    for name, spec in kinds.KINDS.items():
        assert isinstance(spec.body_model, models.LazyTypeAdapter), name
        assert isinstance(spec.body_model, WireValidator), name
        assert spec.body_model.build().pydantic_complete, f"{name} body adapter did not compile"
        if spec.reply_model is not None:
            assert isinstance(spec.reply_model, models.LazyTypeAdapter), name
            assert isinstance(spec.reply_model, WireValidator), name
            assert spec.reply_model.build().pydantic_complete, f"{name} reply adapter did not compile"
    for name, state_spec in kinds.STATE_RECORDS.items():
        assert isinstance(state_spec.body_model, models.LazyTypeAdapter), name
        assert isinstance(state_spec.body_model, WireValidator), name
        assert state_spec.body_model.build().pydantic_complete, f"{name} state adapter did not compile"


def test_concurrent_first_use_of_lazy_adapter_and_deferred_model_in_fresh_interpreter() -> None:
    """Phase 1.1 + C08 + C41 + C42: in a fresh interpreter, models start deferred (not built at
    import), and concurrent first-use validation across 12 threads succeeds cleanly for both a
    LazyTypeAdapter and directly validated WireModel classes."""

    import subprocess
    import sys

    script = r"""
import json
import pickle
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

from custom_messages.wire import models
from custom_messages.wire.kinds import KINDS

assert not models.Frame.__pydantic_complete__, "Frame should be deferred at import time"
assert not models.ReplyErrorNotAllowed.__pydantic_complete__, "ReplyErrorNotAllowed should be deferred at import time"
assert models.Frame.__pydantic_custom_init__ is False
assert isinstance(KINDS["task.request"].body_model, models.LazyTypeAdapter)

sample_frame = json.load(open("contracts/messages/v1/examples/valid/task.request/for-person.json", encoding="utf-8"))
sample_reply = json.load(open("contracts/messages/v1/examples/valid/memory.replace.reply/not_allowed.json", encoding="utf-8"))

barrier = Barrier(12)

def worker(_idx: int) -> tuple[str, str, str, bool]:
    barrier.wait()
    frame = models.Frame.model_validate(sample_frame)
    body = KINDS["task.request"].body_model.validate_python(sample_frame["body"])
    reply = KINDS["memory.replace"].reply_model.validate_python(sample_reply["body"])
    return frame.kind, body.task_id, reply.outcome, isinstance(reply, models.ReplyErrorNotAllowed)

with ThreadPoolExecutor(max_workers=12) as pool:
    results = list(pool.map(worker, range(12)))

assert len(results) == 12
assert len(set(results)) == 1
assert results[0][0] == "task.request"
assert results[0][2] == "not_allowed"
assert results[0][3] is True
assert models.Frame.__pydantic_complete__
assert KINDS["task.request"].body_model._adapter is not None
assert KINDS["memory.replace"].reply_model._adapter is not None
"""
    completed = subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(Path(__file__).resolve().parents[1]),
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr


def test_verified_frame_body_type_guard_and_helpers() -> None:
    """VerifiedFrame enforces WireModel bodies, preserves other_contract=True body=None, and handles MISSING safely."""

    from types import SimpleNamespace
    from pydantic import MISSING
    from custom_messages.wire.frame import ReplayKey, VerifiedFrame, wire_dump, wire_optional

    raw = fixtures.example_frame("task.result", "completed")
    frame = models.Frame.model_validate(raw)
    typed_body = kinds.KINDS["task.result"].body_model.validate_python(raw["body"])
    rk = ReplayKey("inst", "rt", 1, frame.message_id)

    # 1. Non-other_contract rejects raw dicts and None.
    with pytest.raises(TypeError, match="WireModel"):
        VerifiedFrame(
            frame=frame, body=raw["body"], certificate=None, session=None, authority=None,
            replay_key=rk, frame_digest="d", raw=raw,
        )
    with pytest.raises(TypeError, match="WireModel"):
        VerifiedFrame(
            frame=frame, body=None, certificate=None, session=None, authority=None,
            replay_key=rk, frame_digest="d", raw=raw,
        )

    # 2. other_contract=True requires body=None and refuses a WireModel body.
    other = VerifiedFrame(
        frame=frame, body=None, certificate=None, session=None, authority=None,
        replay_key=rk, frame_digest="d", raw=raw, other_contract=True, their_contract_sha256="a" * 64,
    )
    assert other.body is None
    with pytest.raises(TypeError, match="other_contract=True must have body=None"):
        VerifiedFrame(
            frame=frame, body=typed_body, certificate=None, session=None, authority=None,
            replay_key=rk, frame_digest="d", raw=raw, other_contract=True, their_contract_sha256="a" * 64,
        )

    # 3. require_body returns narrowed WireModel or raises TypeError.
    vf = VerifiedFrame(
        frame=frame, body=typed_body, certificate=None, session=None, authority=None,
        replay_key=rk, frame_digest="d", raw=raw,
    )
    assert vf.require_body(models.TaskResultBody) is typed_body
    assert vf.require_body((models.TaskQuestionBody, models.TaskResultBody)) is typed_body
    with pytest.raises(TypeError, match="Expected verified body of type TaskQuestionBody"):
        vf.require_body(models.TaskQuestionBody)
    with pytest.raises(TypeError, match="Expected verified body of type TaskResultBody"):
        other.require_body(models.TaskResultBody)

    # 4. wire_optional maps only MISSING to default; preserves "", 0, False, None.
    assert wire_optional(MISSING) is None
    assert wire_optional(MISSING, "fallback") == "fallback"
    assert wire_optional("", "fallback") == ""
    assert wire_optional(0, 99) == 0
    assert wire_optional(False, True) is False
    assert wire_optional(None, "fallback") is None

    # 5. wire_dump omits MISSING fields and uses wire aliases (e.g. from_ -> "from").
    passed_on = models.TaskAnswerBodyPassedOn.model_validate(
        {"from": "lead", "original_message_id": "019a0000-0000-7000-8000-000000000001"}
    )
    dumped = wire_dump(passed_on)
    assert dumped == {"from": "lead", "original_message_id": "019a0000-0000-7000-8000-000000000001"}

    # 6. Handler decode handles omitted optional fields (MISSING) without falling for bool(MISSING) == True.
    from assistant_gateway.application.delivery_projection import ResolvedProtocol1Delivery
    from assistant_gateway.protocol1_work import decode_person_notify_envelope

    notify_raw = {
        "notice_id": "n_missing_task",
        "recipient": {"type": "person", "delivery_ref": "dr_0123456789abcdef"},
        "text": "Hello without task_id",
        "urgency": "normal",
        "reason": {"source": "agent", "note": "check"},
    }
    notify_body = models.PersonNotifyBody.model_validate(notify_raw)
    assert notify_body.task_id is MISSING
    notify_vf = VerifiedFrame(
        frame=SimpleNamespace(
            kind="person.notify",
            message_id="01928f3a-7b2c-7000-8000-000000000099",
            idempotency_key="person.notify:n_missing_task",
            issuer=SimpleNamespace(agent="lead_1", runtime="lead-host"),
        ),  # type: ignore[arg-type]
        body=notify_body,
        certificate=None,
        session=None,
        authority=None,
        replay_key=rk,
        frame_digest="d",
        raw={"body": notify_raw},
    )
    resolved = ResolvedProtocol1Delivery(
        session_key="web:chat_1",
        session=SimpleNamespace(
            session_key="web:chat_1",
            conversation_id="conv_1",
            owner_canonical_user_id="alice",
            adapter_name="web",
            channel_id="c1",
            user_id="u1",
            thread_id=None,
        ),  # type: ignore[arg-type]
        delivery_ref="dr_0123456789abcdef",
        conversation_id="conv_1",
        owner_canonical_user_id="alice",
        correlation_id="corr_1",
        scheduled_job_id=None,
        original_message_id=None,
        request_record=None,
    )
    env = decode_person_notify_envelope(notify_vf, resolved=resolved)
    assert env.msg_content.source_task_id is None
    assert env.msg_content.text == "Hello without task_id"
