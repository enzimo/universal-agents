"""Startup check for reviewed generated-specialist definitions.

Provisioning plans and their approval live in ``generated_agent_provisioning``.
A generated specialist's bundle holds its definition (``agent.yaml``, which
extends ``TaskSpecialistTemplate`` and lists its default tools) and the record
of the approved change (``provisioning.json``). Before the agent is built this
module checks that the record still describes the definition: the same agent
type and team, the definition file unchanged since approval, and the same
default tools. Default tools grant nothing; every call is decided by the
access service (``custom_agents.access_runtime``).
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Mapping

from pydantic import ValidationError

from custom_messages.contracts.generated_agent_v1 import (
    GeneratedAgentProvisioningRecordV1,
)
from ua_kernel.atomic_io import sha256_bytes


LOGGER = logging.getLogger(__name__)


def _configured_default_tools(agent_config: Mapping[str, Any]) -> tuple[str, ...]:
    return tuple(
        sorted(
            {
                str(item or "").strip()
                for item in agent_config.get("default_tools", []) or []
                if str(item or "").strip()
            }
        )
    )


class GeneratedAgentRuntimeHydrator:
    """Validate one generated definition against its approved record."""

    def __init__(self, agent_config: dict[str, Any]) -> None:
        self.agent_config = agent_config

    def apply(self) -> dict[str, Any]:
        record_path_raw = str(
            self.agent_config.get("provisioning_record_path") or ""
        ).strip()
        if not record_path_raw:
            return self.agent_config
        default_tools = _configured_default_tools(self.agent_config)
        if not default_tools:
            raise ValueError("Provisioned agent definition omitted default_tools.")

        record = self._load_and_validate_record(
            Path(record_path_raw).expanduser().resolve(),
            default_tools=default_tools,
        )
        LOGGER.info(
            "Validated generated-agent provisioning. "
            "event=generated_agent_provisioning_validated agent_type=%s team_id=%s default_tools=%s",
            record.agent_type,
            record.team_id,
            list(default_tools),
        )
        return self.agent_config

    def _load_and_validate_record(
        self,
        record_path: Path,
        *,
        default_tools: tuple[str, ...],
    ) -> GeneratedAgentProvisioningRecordV1:
        try:
            record = GeneratedAgentProvisioningRecordV1.model_validate_json(
                record_path.read_text(encoding="utf-8")
            )
        except (OSError, ValidationError) as exc:
            raise ValueError(
                f"Generated-agent provisioning record is unavailable or invalid: {exc}"
            ) from exc
        if record.status != "ready":
            raise ValueError("Generated-agent provisioning record is not ready.")
        if (
            record.agent_type
            != str(self.agent_config.get("named_agent_type") or "").strip()
        ):
            raise ValueError(
                "Generated-agent provisioning record names another agent type."
            )
        if record.team_id != str(self.agent_config.get("team_id") or "").strip():
            raise ValueError(
                "Generated-agent provisioning record belongs to another team."
            )
        catalog_path = (
            Path(str(self.agent_config.get("agent_definition_source_path") or ""))
            .expanduser()
            .resolve()
        )
        if (
            not catalog_path.is_file()
            or sha256_bytes(catalog_path.read_bytes()) != record.catalog_sha256
        ):
            raise ValueError(
                "Generated-agent catalog changed after reviewed provisioning."
            )
        if record.default_tools != default_tools:
            raise ValueError(
                "Generated-agent default tools do not match the approved record."
            )
        return record


def apply_generated_agent_provisioning(
    agent_config: dict[str, Any],
) -> dict[str, Any]:
    """Apply reviewed generated-definition provenance to runtime configuration."""

    return GeneratedAgentRuntimeHydrator(agent_config).apply()
