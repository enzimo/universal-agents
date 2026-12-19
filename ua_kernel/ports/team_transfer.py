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


class TeamImportReviewPruneResultView(Protocol):
    """Structural view of ``team_transfer.review_cleanup.TeamImportReviewPruneResult``."""

    @property
    def retention_days(self) -> int: ...

    @property
    def reviews_removed(self) -> int: ...

    @property
    def files_removed(self) -> int: ...

    @property
    def bytes_removed(self) -> int: ...

    @property
    def skipped(self) -> int: ...

    def instruction_sentence(self) -> str:
        """One sentence for InternalImprovementAgent's run instructions."""


class TeamImportReviewCleanupPort(Protocol):
    """Port implemented by ``team_transfer.review_cleanup`` (DP10) for maintenance review pruning."""

    def prune_finished_team_import_reviews(
        self,
        layout: InstanceLayout,
        *,
        retention_days: int | None = None,
        now: float | None = None,
    ) -> TeamImportReviewPruneResultView:
        """Remove finished ``runtime/team-import/review`` folders older than ``retention_days``."""


__all__ = [
    "TeamImportGuardPort",
    "TeamImportReviewCleanupPort",
    "TeamImportReviewPruneResultView",
    "TeamTransferBrokerPort",
    "TransferSectionSummary",
]
