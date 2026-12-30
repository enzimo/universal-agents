"""Pure declarative MCP hosting contract models and start-failure types (DT, CP6d).

A hosted tool's schemas may refer only to their own parts (``#/$defs/...``)
and to the JSON Schema meta-schemas the library ships. With its default
settings ``jsonschema`` fetches a ``$ref`` that names an address or a file
while it validates, and quotes what it found in the validation error. A hosted
definition is written by an agent and checked here in every process that
loads one, so checking it must never open an address or a file.
"""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum
import json
import re
from typing import Any

from jsonschema.exceptions import SchemaError, best_match
from jsonschema.validators import Draft202012Validator
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from referencing import Registry
from referencing.exceptions import Unresolvable

from custom_messages.contracts.common_v1 import (
    contract_sha256,
    utc_now,
)

HOSTED_MCP_SCHEMA_VERSION = 1
# The broker's answer when a hosted server's sidecar could not start
# (``HostedMCPStartError``): "temporarily unavailable", with this reason code.
HOSTED_MCP_START_FAILED = "hosted_mcp_start_failed"
HOSTED_MCP_START_FAILED_STATUS = 503
# How a hosted server's connection record names the server (``MCPConnectionDescriptorV1.source_locator``):
# this prefix and the hosted server id. The hosting service finds the connection by it when it
# installs or removes the server, the broker finds the server of a connection by it, and the team
# transfer maps it when the team gets a new id (``team_transfer.integrations``).
_HOSTED_SOURCE_LOCATOR_PREFIX = "hosted:"
_NAME = re.compile(r"[a-z][a-z0-9_.-]{0,119}\Z")
_TOOL_NAME = re.compile(r"[A-Za-z][A-Za-z0-9_.-]{0,127}\Z")
# An empty registry has no way to retrieve a schema, so a reference outside the
# tool's own schema is refused as unresolvable instead of being fetched (module
# docstring). ``referencing`` is the library ``jsonschema`` resolves references with.
_OWN_SCHEMA_ONLY: Registry[Any] = Registry()
UNUSABLE_OUTPUT_SCHEMA_REFERENCE = (
    "output_schema has a reference that cannot be followed. A hosted tool's schema may refer only to its own "
    "parts, never to an address or a file, and a reference must not lead back to itself."
)


def _check_schema(field_name: str, schema: dict[str, Any]) -> None:
    """Raise ``ValueError`` when ``schema`` is not a valid JSON Schema (draft 2020-12).

    ``SchemaError`` is not a ``ValueError``, so pydantic would let it escape as
    an unexpected error instead of reporting an invalid definition; neither is the
    ``RecursionError`` a schema nested thousands of levels deep raises.
    """

    try:
        Draft202012Validator.check_schema(schema)
    except SchemaError as exc:
        raise ValueError(f"{field_name} is not a valid JSON Schema: {exc.message}") from None
    except RecursionError:
        raise ValueError(f"{field_name} is nested too deeply to check.") from None


def _check_static_response(output_schema: dict[str, Any], static_response: dict[str, Any]) -> None:
    """Raise ``ValueError`` when ``static_response`` does not fit ``output_schema``.

    References resolve only inside ``output_schema`` (``_OWN_SCHEMA_ONLY``). One
    outside it or to a part it does not have raises ``Unresolvable``, and one
    that leads back to itself (``{"$ref": "#"}``) raises ``RecursionError``;
    both are reported as an unusable reference.
    """

    validator = Draft202012Validator(output_schema, registry=_OWN_SCHEMA_ONLY)
    try:
        problem = best_match(validator.iter_errors(static_response))
    except (Unresolvable, RecursionError):
        raise ValueError(UNUSABLE_OUTPUT_SCHEMA_REFERENCE) from None
    if problem is not None:
        raise ValueError(f"static_response does not match output_schema: {problem.message}")


class HostedMCPBehavior(StrEnum):
    ECHO_ARGUMENTS = "echo_arguments"
    STATIC_RESPONSE = "static_response"


class HostedMCPLifecycle(StrEnum):
    PENDING = "pending"
    STOPPED = "stopped"
    RUNNING = "running"
    REMOVED = "removed"


class HostedMCPToolDefinitionV1(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, str_strip_whitespace=True)

    name: str
    description: str = Field(default="", max_length=4000)
    input_schema: dict[str, Any] = Field(
        default_factory=lambda: {"type": "object", "additionalProperties": False}
    )
    output_schema: dict[str, Any] | None = None
    behavior: HostedMCPBehavior
    static_response: dict[str, Any] | None = None

    @field_validator("name")
    @classmethod
    def _validate_name(cls, value: str) -> str:
        normalized = str(value or "").strip()
        if not _TOOL_NAME.fullmatch(normalized):
            raise ValueError("Hosted MCP tool names must be exact MCP operation names.")
        return normalized

    @model_validator(mode="after")
    def _validate_contract(self) -> "HostedMCPToolDefinitionV1":
        _check_schema("input_schema", self.input_schema)
        if self.output_schema is not None:
            _check_schema("output_schema", self.output_schema)
        if self.behavior == HostedMCPBehavior.STATIC_RESPONSE:
            if self.static_response is None:
                raise ValueError("static_response behavior requires a response object.")
            if self.output_schema is not None:
                _check_static_response(self.output_schema, self.static_response)
        elif self.static_response is not None:
            raise ValueError("Only static_response behavior accepts static_response data.")
        return self


def hosted_source_locator(hosted_server_id: str) -> str:
    """The ``source_locator`` of the connection record that serves the hosted server ``hosted_server_id``."""

    return f"{_HOSTED_SOURCE_LOCATOR_PREFIX}{hosted_server_id}"


def hosted_server_id_of(source_locator: str) -> str:
    """The hosted server id a hosted connection's ``source_locator`` names."""

    return source_locator.removeprefix(_HOSTED_SOURCE_LOCATOR_PREFIX)


class MCPHostedServerDefinitionV1(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: int = HOSTED_MCP_SCHEMA_VERSION
    hosted_server_id: str
    definition_digest: str = ""
    server_name: str
    purpose: str = Field(min_length=1, max_length=2000)
    owner_canonical_user_id: str = Field(min_length=1, max_length=240)
    team_id: str = Field(min_length=1, max_length=240)
    target_agent_types: tuple[str, ...]
    tools: tuple[HostedMCPToolDefinitionV1, ...]
    bind_host: str
    port: int = Field(ge=1024, le=65535)
    lifecycle: HostedMCPLifecycle
    created_at_utc: datetime
    updated_at_utc: datetime
    installed_by_principal_id: str | None = None
    last_transition_by_principal_id: str | None = None

    @field_validator("server_name")
    @classmethod
    def _validate_server_name(cls, value: str) -> str:
        normalized = str(value or "").strip().lower()
        if not _NAME.fullmatch(normalized):
            raise ValueError("Hosted MCP server names must be lowercase semantic names.")
        return normalized

    @model_validator(mode="after")
    def _validate_definition(self) -> "MCPHostedServerDefinitionV1":
        names = [tool.name for tool in self.tools]
        if not names or len(names) != len(set(names)):
            raise ValueError("Hosted MCP definitions require unique tools.")
        expected = self.calculate_definition_digest()
        if self.definition_digest and self.definition_digest != expected:
            raise ValueError("Hosted MCP definition digest mismatch.")
        expected_id = f"mcp_host_{self.server_name}_{expected[:16]}"
        if self.hosted_server_id != expected_id:
            raise ValueError("Hosted MCP server id does not match its definition.")
        return self

    def calculate_definition_digest(self) -> str:
        return contract_sha256(
            self.model_dump(
                mode="json",
                exclude={
                    "hosted_server_id",
                    "definition_digest",
                    "lifecycle",
                    "created_at_utc",
                    "updated_at_utc",
                    "installed_by_principal_id",
                    "last_transition_by_principal_id",
                },
            )
        )

    @classmethod
    def build(cls, **values: Any) -> "MCPHostedServerDefinitionV1":
        now = values.get("created_at_utc") or utc_now()
        normalized_values = {
            **values,
            "server_name": str(values.get("server_name") or "").strip().lower(),
            "target_agent_types": tuple(values.get("target_agent_types") or ()),
            "tools": tuple(
                item
                if isinstance(item, HostedMCPToolDefinitionV1)
                else HostedMCPToolDefinitionV1.model_validate(item)
                for item in values.get("tools") or ()
            ),
            "lifecycle": HostedMCPLifecycle(str(values.get("lifecycle") or "")),
        }
        seed = cls.model_construct(
            schema_version=HOSTED_MCP_SCHEMA_VERSION,
            hosted_server_id="pending",
            definition_digest="",
            created_at_utc=now,
            updated_at_utc=values.get("updated_at_utc") or now,
            installed_by_principal_id=normalized_values.get(
                "installed_by_principal_id"
            ),
            last_transition_by_principal_id=normalized_values.get(
                "last_transition_by_principal_id"
            ),
            **{
                key: value
                for key, value in normalized_values.items()
                if key
                not in {
                    "created_at_utc",
                    "updated_at_utc",
                    "installed_by_principal_id",
                    "last_transition_by_principal_id",
                }
            },
        )
        digest = seed.calculate_definition_digest()
        return cls.model_validate(
            {
                **seed.model_dump(mode="python"),
                "hosted_server_id": f"mcp_host_{seed.server_name}_{digest[:16]}",
                "definition_digest": digest,
            }
        )


class HostedMCPStartFailureV1(BaseModel):
    """Why the broker could not start the sidecar of a server set to run, and when it last tried.

    The broker writes it beside the server's running state and deletes it when
    a start succeeds or the server is stopped; the server stays set to run, so
    the broker tries again at its next start and when an agent uses the tools.
    A missing file means no failure, so instances that never wrote one need no
    upgrade step.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: int = 1
    hosted_server_id: str = Field(min_length=1, max_length=240)
    reason: str = Field(min_length=1, max_length=4000)
    failed_at: datetime


class HostedMCPStartError(RuntimeError):
    """A hosted MCP server's sidecar did not start; the message says why and what to do.

    A start failure is not a refusal: what failed is the server's process, for
    example on a port another process holds, not anyone's access. Nothing about
    access or the connection changes when someone frees that port, so a caller
    that waits for such a change would wait forever.
    The broker therefore answers it with ``HOSTED_MCP_START_FAILED_STATUS``
    (503) and ``HOSTED_MCP_START_FAILED``, never with a refusal's 403, and the
    agents' loader (``custom_agents.mcp_server_tools``) tries the server again
    on its schedule, as it does a server that does not answer. Both clients of
    the broker (the agent's ``BrokeredMCPClient`` and the manager's
    ``MCPHostingAdministration``) raise this error again from that answer, so
    agents, Web Chat and ``/mcp`` all show the same reason. It is a
    ``RuntimeError`` so those callers' existing handling shows its text.
    """

    def broker_answer(self) -> dict[str, str]:
        """The JSON body of the broker's answer: the reason, and the code that marks a start failure."""

        return {"error": str(self), "reason_code": HOSTED_MCP_START_FAILED}

    @classmethod
    def from_broker_answer(cls, status_code: int, body: str) -> "HostedMCPStartError | None":
        """The error again from the broker's answer, or ``None`` when the answer is not a start failure.

        Only the 503 that carries ``HOSTED_MCP_START_FAILED`` counts: any other
        503 (for example from a proxy) stays an ordinary HTTP error.
        """

        if status_code != HOSTED_MCP_START_FAILED_STATUS:
            return None
        try:
            payload = json.loads(body)
        except ValueError:
            return None
        if not isinstance(payload, dict) or payload.get("reason_code") != HOSTED_MCP_START_FAILED:
            return None
        return cls(str(payload.get("error") or "").strip() or "The hosted MCP server could not start.")


def start_failure_sentence(reason: str, failed_at: datetime) -> str:
    """The plain words lists of hosted servers use for a server set to run whose sidecar did not start.

    It takes plain values so the agents' list, which has a listed row, and
    ``/mcp``, which has the gateway's copy of that row, say the same thing.
    """

    return f"Set to run, but it could not start: {reason} (last tried {failed_at:%Y-%m-%d %H:%M} UTC)"


__all__ = [
    "HOSTED_MCP_SCHEMA_VERSION",
    "HOSTED_MCP_START_FAILED",
    "HOSTED_MCP_START_FAILED_STATUS",
    "HostedMCPBehavior",
    "HostedMCPLifecycle",
    "HostedMCPStartError",
    "HostedMCPStartFailureV1",
    "HostedMCPToolDefinitionV1",
    "MCPHostedServerDefinitionV1",
    "hosted_server_id_of",
    "hosted_source_locator",
    "start_failure_sentence",
]
