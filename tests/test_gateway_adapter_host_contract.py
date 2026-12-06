from __future__ import annotations

import json
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator, FormatChecker

from assistant_gateway.contracts.adapter_host_v1 import (
    ADAPTER_HOST_PROTOCOL_VERSION,
    AdapterHostContractError,
    decode_adapter_host_message_v1,
    encode_adapter_host_message_v1,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
SCHEMA_PATH = (
    REPO_ROOT
    / "data"
    / "schemas"
    / "gateway_adapter"
    / "v1"
    / "adapter_host.schema.json"
)
FIXTURE_PATH = SCHEMA_PATH.parent / "fixtures" / "conformance_cases.json"
MANIFEST_PATH = SCHEMA_PATH.parent / "manifest.json"


def _contract_cases() -> dict:
    return json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))


def _schema_validator() -> Draft202012Validator:
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    Draft202012Validator.check_schema(schema)
    return Draft202012Validator(
        schema,
        format_checker=FormatChecker(),
    )


def test_adapter_host_valid_fixtures_match_schema_and_python_contract() -> None:
    cases = _contract_cases()
    validator = _schema_validator()

    assert cases["protocol_version"] == ADAPTER_HOST_PROTOCOL_VERSION
    for case in cases["valid"]:
        payload = case["payload"]
        validator.validate(payload)
        message = decode_adapter_host_message_v1(payload)
        encoded = encode_adapter_host_message_v1(message)
        validator.validate(encoded)
        assert encoded["protocol_version"] == ADAPTER_HOST_PROTOCOL_VERSION
        assert encoded["message_type"] == payload["message_type"]


def test_adapter_host_invalid_fixtures_have_stable_error_categories() -> None:
    cases = _contract_cases()
    validator = _schema_validator()

    for case in cases["invalid"]:
        payload = case["payload"]
        assert list(validator.iter_errors(payload)), case["name"]
        with pytest.raises(AdapterHostContractError) as error:
            decode_adapter_host_message_v1(payload)
        assert error.value.error_code == case["error_code"], case["name"]
