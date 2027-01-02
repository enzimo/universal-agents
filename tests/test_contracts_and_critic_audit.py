"""Regression tests for the contracts audit and two tooling checks that were red on ``main``.

- A hosted MCP tool's ``output_schema`` is checked against its ``static_response``
  in every process that loads a hosted definition. A ``$ref`` in that schema must
  never make the process fetch an address or read a file, and a schema that
  cannot be used must be refused as an invalid definition (a pydantic
  ``ValidationError``), not escape as an unexpected error.
- Every path ``mypy.ini`` lists under ``files`` exists, so a plain ``mypy`` run
  checks the project instead of stopping at a missing directory.
- Contract fields that arrive from other processes, agents or stored records
  report a wrong value as a validation error instead of crashing with a raw
  ``TypeError``, ``OverflowError`` or ``RecursionError``.
"""

from __future__ import annotations

import configparser
from collections.abc import Iterator
from datetime import datetime, timedelta, timezone
from glob import glob
import http.server
import json
from pathlib import Path
import threading
from typing import Any

from pydantic import ValidationError
import pytest

from custom_messages.contracts.common_v1 import PrincipalDescriptorV1, PrincipalType
from custom_messages.contracts.credentials_v1 import SecureCredentialCollectionRequest
from custom_messages.contracts.execution_v1 import ActivationRecordV2, ExecutionActivationKind
from custom_messages.contracts.mcp_hosting_v1 import (
    UNUSABLE_OUTPUT_SCHEMA_REFERENCE,
    HostedMCPLifecycle,
    HostedMCPToolDefinitionV1,
    MCPHostedServerDefinitionV1,
)
from custom_messages.contracts.replied_message_v1 import decode_replied_message
from custom_messages.contracts.schedule_worker_v1 import ScheduleWorkerPolicySpecV1
from tests.execution_access_support import activation

REPO_ROOT = Path(__file__).resolve().parents[1]
SECRET = "contents-the-validator-must-never-read"
# Moved to UTC, these fall before year 1 and after year 9999.
BEFORE_YEAR_ONE = "0001-01-01T00:00:00+05:00"
AFTER_YEAR_9999 = "9999-12-31T23:59:59-05:00"


class _SchemaServer(http.server.BaseHTTPRequestHandler):
    """Answers every GET with a schema that quotes ``SECRET`` and records the request."""

    requests: list[str] = []

    def do_GET(self) -> None:  # noqa: N802 - name required by BaseHTTPRequestHandler
        type(self).requests.append(self.path)
        body = json.dumps({"const": SECRET}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002 - signature of the base class
        return


@pytest.fixture
def schema_server() -> Iterator[tuple[str, list[str]]]:
    """A loopback HTTP server that serves a schema; yields its URL and the requests it received."""

    requests: list[str] = []
    handler = type("Handler", (_SchemaServer,), {"requests": requests})
    server = http.server.HTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/schema.json", requests
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def _static_tool(output_schema: dict[str, Any], static_response: dict[str, Any] | None = None) -> dict[str, Any]:
    return {
        "name": "answer",
        "behavior": "static_response",
        "static_response": {"value": 1} if static_response is None else static_response,
        "output_schema": output_schema,
    }


def _definition(tool: dict[str, Any]) -> MCPHostedServerDefinitionV1:
    return MCPHostedServerDefinitionV1.build(
        server_name="audit-static",
        purpose="Return a reviewed static answer.",
        owner_canonical_user_id="usr_owner",
        team_id="team_audit",
        target_agent_types=("TeamArchitect",),
        tools=(tool,),
        bind_host="127.0.0.1",
        port=8765,
        lifecycle=HostedMCPLifecycle.PENDING,
    )


def test_an_output_schema_that_names_an_address_is_refused_without_fetching_it(
    schema_server: tuple[str, list[str]],
) -> None:
    url, requests = schema_server

    with pytest.raises(ValidationError) as caught:
        HostedMCPToolDefinitionV1.model_validate(_static_tool({"$ref": url}))

    assert requests == []
    assert UNUSABLE_OUTPUT_SCHEMA_REFERENCE in str(caught.value)
    assert SECRET not in str(caught.value)


def test_an_output_schema_that_names_a_file_is_refused_without_reading_it(tmp_path: Path) -> None:
    secret_schema = tmp_path / "secret.json"
    secret_schema.write_text(json.dumps({"const": SECRET}), encoding="utf-8")

    with pytest.raises(ValidationError) as caught:
        HostedMCPToolDefinitionV1.model_validate(_static_tool({"$ref": secret_schema.as_uri()}))

    assert UNUSABLE_OUTPUT_SCHEMA_REFERENCE in str(caught.value)
    assert SECRET not in str(caught.value)


def test_loading_a_stored_definition_never_fetches_a_reference_in_it(schema_server: tuple[str, list[str]]) -> None:
    """A stored definition is checked again by every process that reads it back."""

    url, requests = schema_server
    stored = _definition(_static_tool({"type": "object"})).model_dump(mode="json")
    stored["tools"][0]["output_schema"] = {"$ref": url}

    with pytest.raises(ValidationError) as caught:
        MCPHostedServerDefinitionV1.model_validate(stored)

    assert requests == []
    assert SECRET not in str(caught.value)


@pytest.mark.parametrize(
    "output_schema",
    [
        pytest.param({"$ref": "#"}, id="leads-back-to-itself"),
        pytest.param({"$ref": "#/$defs/missing"}, id="part-it-does-not-have"),
        pytest.param({"$defs": {"loop": {"$ref": "#/$defs/loop"}}, "$ref": "#/$defs/loop"}, id="loop-through-defs"),
    ],
)
def test_an_output_schema_reference_that_cannot_be_followed_is_an_invalid_definition(
    output_schema: dict[str, Any],
) -> None:
    with pytest.raises(ValidationError) as caught:
        HostedMCPToolDefinitionV1.model_validate(_static_tool(output_schema))

    assert UNUSABLE_OUTPUT_SCHEMA_REFERENCE in str(caught.value)


def test_references_to_the_schemas_own_parts_still_check_the_static_response() -> None:
    output_schema = {
        "$defs": {"answer": {"type": "object", "properties": {"value": {"type": "integer"}}, "required": ["value"]}},
        "$ref": "#/$defs/answer",
    }

    accepted = HostedMCPToolDefinitionV1.model_validate(_static_tool(output_schema, {"value": 7}))
    with pytest.raises(ValidationError) as caught:
        HostedMCPToolDefinitionV1.model_validate(_static_tool(output_schema, {"value": "seven"}))

    assert accepted.static_response == {"value": 7}
    assert "static_response does not match output_schema: 'seven' is not of type 'integer'" in str(caught.value)


def test_a_reference_to_a_bundled_meta_schema_still_resolves() -> None:
    """The library's own meta-schemas stay reachable; they are shipped with it, never fetched."""

    output_schema = {"$ref": "https://json-schema.org/draft/2020-12/schema"}

    accepted = HostedMCPToolDefinitionV1.model_validate(_static_tool(output_schema, {"type": "object"}))
    with pytest.raises(ValidationError):
        HostedMCPToolDefinitionV1.model_validate(_static_tool(output_schema, {"type": 5}))

    assert accepted.static_response == {"type": "object"}


@pytest.mark.parametrize("field_name", ["input_schema", "output_schema"])
def test_an_invalid_schema_is_an_invalid_definition_not_an_unexpected_error(field_name: str) -> None:
    tool = {"name": "echo", "behavior": "echo_arguments", field_name: {"type": 5}}

    with pytest.raises(ValidationError) as caught:
        HostedMCPToolDefinitionV1.model_validate(tool)

    assert f"{field_name} is not a valid JSON Schema" in str(caught.value)


def test_a_schema_nested_too_deeply_to_check_is_an_invalid_definition() -> None:
    schema: dict[str, Any] = {"type": "object"}
    for _ in range(3000):
        schema = {"type": "object", "properties": {"a": schema}}

    with pytest.raises(ValidationError) as caught:
        HostedMCPToolDefinitionV1.model_validate({"name": "echo", "behavior": "echo_arguments", "input_schema": schema})

    assert "input_schema is nested too deeply to check" in str(caught.value)


@pytest.mark.parametrize("attributes", [None, [1, 2], 5])
def test_principal_attributes_that_are_not_an_object_are_a_validation_error(attributes: Any) -> None:
    """The broker refuses such a request as invalid instead of failing with an unexpected error."""

    with pytest.raises(ValidationError) as caught:
        PrincipalDescriptorV1.model_validate(
            {"principal_type": PrincipalType.AGENT, "principal_id": "agent_1", "attributes": attributes}
        )

    assert "contract attributes must be a JSON object" in str(caught.value)


@pytest.mark.parametrize("moment", [BEFORE_YEAR_ONE, AFTER_YEAR_9999])
def test_a_time_with_no_utc_date_is_a_validation_error(moment: str) -> None:
    with pytest.raises(ValidationError) as credential:
        SecureCredentialCollectionRequest(service_name="svc", credential_key="k", purpose="p", expires_at=moment)
    with pytest.raises(ValidationError) as policy:
        ScheduleWorkerPolicySpecV1.model_validate({"expires_at_utc": moment})

    assert "expires_at is outside the supported date range" in str(credential.value)
    assert "expires_at_utc is outside the supported date range" in str(policy.value)


def test_a_stored_activation_with_a_naive_activation_time_and_an_expiry_is_a_validation_error() -> None:
    now = datetime.now(timezone.utc)
    stored = activation(
        ExecutionActivationKind.RUN,
        resource_id="job_1",
        resource_digest="a" * 64,
        expires_at=now + timedelta(hours=1),
    ).model_dump(mode="json")
    stored["activated_at_utc"] = now.replace(tzinfo=None).isoformat()

    with pytest.raises(ValidationError) as caught:
        ActivationRecordV2.model_validate(stored)

    assert "activated_at_utc must include a timezone" in str(caught.value)


@pytest.mark.parametrize("moment", [BEFORE_YEAR_ONE, AFTER_YEAR_9999])
def test_a_replied_message_time_with_no_utc_date_is_left_out(moment: str) -> None:
    """The decoder leaves out a time it cannot read, as its docstring promises, instead of raising."""

    decoded = decode_replied_message({"author": "other", "text": "hi", "sent_at": moment})

    assert decoded is not None
    assert decoded.text == "hi"
    assert decoded.sent_at is None


def test_every_path_mypy_ini_lists_under_files_exists() -> None:
    config = configparser.ConfigParser()
    config.read(REPO_ROOT / "mypy.ini", encoding="utf-8")
    entries = [entry.strip() for entry in config["mypy"]["files"].split(",") if entry.strip()]

    missing = [entry for entry in entries if not glob(str(REPO_ROOT / entry))]

    assert entries
    assert missing == []
