"""Cross-layer port Protocols for team transfer checks and broker helpers (P31)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

from ua_kernel.instance_layout import InstanceLayout


@dataclass(frozen=True)
class TransferSectionSummary:
    """Minimal export-section description rendered on the broker's team-export page."""

    name: str
    encrypted: bool


class TeamImportGuardPort(Protocol):
    """Port implemented by ``team_transfer.runtime_guard`` (DP10) for startup import guard."""

    def require_finished_import(self, layout: InstanceLayout) -> None:
        """Raise ``RuntimeError`` when an unfinished team import still owns ``layout``."""


class TeamTransferBrokerPort(Protocol):
    """Port implemented by ``team_transfer`` (DP10) for broker credential transfer routes."""

    def upgrade_broker_credential_records(
        self,
        document: Any,
        target_version: int,
    ) -> list[dict[str, Any]]:
        """Upgrade a decrypted ``broker_credentials`` ``SectionDocumentV1`` to ``target_version``."""

    def transfer_sections(self) -> tuple[TransferSectionSummary, ...]:
        """Return ordered export section summaries for the team-export page."""


__all__ = [
    "TeamImportGuardPort",
    "TeamTransferBrokerPort",
    "TransferSectionSummary",
]
