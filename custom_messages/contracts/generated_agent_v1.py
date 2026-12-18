"""Pure generated-agent provisioning record contract (DT, CP6d)."""

from __future__ import annotations

import logging
import re
from datetime import datetime, timezone
from typing import Literal

from pydantic import Field, field_validator, model_validator

from custom_messages.contracts.access_v2 import ChangeApprovalRecordV1
from custom_messages.contracts.common_v1 import ContractModel
from custom_messages.wire.ids import AGENT_TYPE

LOGGER = logging.getLogger(__name__)

GENERATED_AGENT_RECORD_SCHEMA_VERSION: Literal[3] = 3
MAX_GENERATED_DEFAULT_TOOLS = 8
GENERATED_AGENT_TEMPLATE_NAME: Literal["TaskSpecialistTemplate"] = (
    "TaskSpecialistTemplate"
)
_SHA256_PATTERN = re.compile(r"[0-9a-f]{64}")
_STORED_AGENT_TYPE_PATTERN = re.compile(r"^[A-Za-z][A-Za-z0-9_]{2,63}\Z")
_LOGGED_OVER_CAP_STORED_AGENT_TYPES: set[str] = set()


def validate_stored_agent_type_name(value: str) -> str:
    """Validate an agent type name on a stored provisioning receipt (allows historical 26-64 char records)."""

    normalized = str(value or "").strip()
    if not _STORED_AGENT_TYPE_PATTERN.fullmatch(normalized):
        raise ValueError(
            "stored agent type names must start with a letter and contain 3-64 letters, numbers, or underscores."
        )
    if len(normalized) > AGENT_TYPE.cap and normalized not in _LOGGED_OVER_CAP_STORED_AGENT_TYPES:
        _LOGGED_OVER_CAP_STORED_AGENT_TYPES.add(normalized)
        LOGGER.warning(
            "Stored provisioning receipt references a historical agent type longer than the protocol 1 cap "
            "(%s chars, max %s). event=stored_agent_type_over_cap agent_type=%s",
            len(normalized),
            AGENT_TYPE.cap,
            normalized,
        )
    return normalized


class GeneratedAgentProvisioningRecordV1(ContractModel):
    """Language-neutral activation/rollback record stored beside a generated bundle."""

    schema_version: Literal[3] = GENERATED_AGENT_RECORD_SCHEMA_VERSION
    record_type: Literal["generated_agent_provisioning"] = (
        "generated_agent_provisioning"
    )
    provisioning_id: str = Field(min_length=1, max_length=240)
    change_id: str = Field(min_length=1, max_length=240)
    plan_digest: str = Field(min_length=64, max_length=64)
    status: Literal["ready", "rolled_back"]
    agent_type: str = Field(min_length=3, max_length=64)
    template_name: Literal["TaskSpecialistTemplate"] = GENERATED_AGENT_TEMPLATE_NAME
    team_id: str = Field(min_length=1, max_length=240)
    owner_canonical_user_id: str = Field(min_length=1, max_length=240)
    actor_principal_id: str = Field(min_length=1, max_length=240)
    default_tools: tuple[str, ...] = Field(
        min_length=1,
        max_length=MAX_GENERATED_DEFAULT_TOOLS,
    )
    catalog_sha256: str = Field(min_length=64, max_length=64)
    approval: ChangeApprovalRecordV1
    created_at_utc: datetime
    applied_at_utc: datetime
    rolled_back_at_utc: datetime | None = None

    @field_validator("plan_digest", "catalog_sha256")
    @classmethod
    def _validate_sha256(cls, value: str) -> str:
        normalized = str(value or "").strip().lower()
        if not _SHA256_PATTERN.fullmatch(normalized):
            raise ValueError("provisioning digests must be lowercase SHA-256 values")
        return normalized

    @field_validator("agent_type")
    @classmethod
    def _validate_agent_type(cls, value: str) -> str:
        return validate_stored_agent_type_name(value)

    @field_validator("created_at_utc", "applied_at_utc", "rolled_back_at_utc")
    @classmethod
    def _normalize_time(cls, value: datetime | None) -> datetime | None:
        if value is None:
            return None
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("provisioning timestamps must include a timezone")
        return value.astimezone(timezone.utc)

    @model_validator(mode="after")
    def _validate_provenance(self) -> GeneratedAgentProvisioningRecordV1:
        if self.plan_digest == self.catalog_sha256:
            raise ValueError(
                "plan and catalog digests must describe distinct artifacts"
            )
        if list(self.default_tools) != sorted(set(self.default_tools)):
            raise ValueError("generated default tools must be unique and sorted")
        if self.status == "ready" and self.rolled_back_at_utc is not None:
            raise ValueError("ready provisioning cannot have a rollback timestamp")
        if self.status == "rolled_back" and self.rolled_back_at_utc is None:
            raise ValueError("rolled-back provisioning requires a rollback timestamp")
        return self


__all__ = [
    "GENERATED_AGENT_RECORD_SCHEMA_VERSION",
    "GENERATED_AGENT_TEMPLATE_NAME",
    "GeneratedAgentProvisioningRecordV1",
    "MAX_GENERATED_DEFAULT_TOOLS",
    "validate_stored_agent_type_name",
]
