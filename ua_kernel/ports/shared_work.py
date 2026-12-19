"""Cross-layer port Protocol for shared-work record_busy enrichment and folder-claim pre-checks (CP5)."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime
from typing import Any, Protocol


class RecordBusyEnrichmentPort(Protocol):
    """Port implemented by ``custom_agents.record_busy_enrichment`` (DP12) for DP7s tool modules."""

    def refusal_details(
        self,
        agent: Any,
        reason: Any,
        details: Mapping[str, Any],
        *,
        task_id: str | None = None,
    ) -> dict[str, Any]:
        """Enrich a ``record_busy`` refusal payload with privacy-filtered overlapping claims and notes."""

    def check_writable_folder_claims(
        self,
        agent: Any,
        scope: Any,
        *,
        tool_id: str,
        unconfined: bool = False,
        data_folders: tuple[Any, ...] = (),
        now: datetime | None = None,
    ) -> dict[str, Any] | None:
        """Pre-check active claims overlapping writable folders for shell or Python execution."""


__all__ = ["RecordBusyEnrichmentPort"]
