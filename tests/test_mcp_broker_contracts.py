"""Contract tests for the neutral MCP broker boundary."""

from __future__ import annotations

import json

import pytest
from mcp import types
from pydantic import ValidationError

from custom_messages.contracts.common_v1 import (
    PrincipalDescriptorV1,
    PrincipalType,
)
from custom_messages.contracts.mcp_v1 import (
    MCPInvocationRequestV1,
    MCPToolResultV1,
)
from access_control.identity import ContextVerifier
from tests.broker_access_support import context_verify_keys, signed_task_context


def test_mcp_native_result_round_trips_without_strands_projection() -> None:
    sdk_result = types.CallToolResult.model_validate(
        {
            "content": [
                {"type": "text", "text": "complete"},
                {
                    "type": "image",
                    "data": "aW1hZ2UtYnl0ZXM=",
                    "mimeType": "image/png",
                },
            ],
            "structuredContent": {"score": 0.75, "nested": {"ok": True}},
            "_meta": {"trace": "trace-1"},
            "isError": False,
        }
    )

    portable = MCPToolResultV1.from_sdk_result(sdk_result)
    wire = json.loads(portable.model_dump_json(by_alias=True, exclude_none=True))
    restored = types.CallToolResult.model_validate(wire)

    assert restored == sdk_result
    assert wire["content"][1]["data"] == "aW1hZ2UtYnl0ZXM="
    assert "status" not in wire
    assert "toolUseId" not in wire


def test_mcp_invocation_contract_rejects_unowned_authority_fields() -> None:
    principal = PrincipalDescriptorV1(
        principal_type=PrincipalType.AGENT,
        principal_id="agent_contract",
        team_id="team_contract",
        named_agent_type="TeamArchitect",
        on_behalf_of_user_id="usr_contract",
    )

    with pytest.raises(ValidationError, match="extra_forbidden"):
        MCPInvocationRequestV1.model_validate(
            {
                "record_digest": "a" * 64,
                "operation_name": "read",
                "arguments": {},
                "tool_use_id": "tool-use-1",
                "task_id": "task-1",
                "principal": principal.model_dump(mode="json"),
                "authorization_allowed": True,
            }
        )


def test_mcp_invocation_contract_carries_the_signed_task_context_only() -> None:
    principal = PrincipalDescriptorV1(
        principal_type=PrincipalType.AGENT,
        principal_id="agent_contract",
        team_id="team-1",
        named_agent_type="TeamArchitect",
        on_behalf_of_user_id="user-1",
    )
    signed = signed_task_context("user-1")
    payload = {
        "record_digest": "a" * 64,
        "operation_name": "read",
        "tool_use_id": "tool-use-1",
        "principal": principal.model_dump(mode="json"),
        "task_context": signed,
    }

    request = MCPInvocationRequestV1.model_validate(payload)
    wire = json.loads(request.model_dump_json(by_alias=True, exclude_none=True))

    # The broker verifies this signature, so it must still verify after the wire.
    verified = ContextVerifier.from_value(context_verify_keys()).verify(
        wire["task_context"], team_id="team-1"
    )
    assert verified.person_id == "user-1"
    # The account link, never the request, chooses the credential.
    for field in ("credential_binding_id", "credential_key", "account_link"):
        with pytest.raises(ValidationError, match="extra_forbidden"):
            MCPInvocationRequestV1.model_validate({**payload, field: "chosen"})
