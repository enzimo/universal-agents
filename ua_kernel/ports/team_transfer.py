"""P31 TeamTransfer ports: narrow Protocol for import-guard checks (impl: DP10)."""

from __future__ import annotations

from typing import Protocol

from ua_kernel.instance_layout import InstanceLayout


class TeamImportGuardPort(Protocol):
    """Refuse process startup while a team import review is unfinished (P31, impl: DP10)."""

    def require_finished_import(self, layout: InstanceLayout) -> None: ...
