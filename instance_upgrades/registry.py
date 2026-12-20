"""Phase-keyed registry executing active one-time ``instance_upgrades`` steps.

Every launcher (``docker/launch_headless.py`` and ``docker/run_bundle.py``) drives its
upgrade phases exclusively through this registry — there is no second parallel path.
OS child-process spawning remains in the launcher via ``UpgradeStepContext.run_child`` so
``instance_upgrades.registry`` never imports ``subprocess``.

Active upgrade steps (0.10.x -> 0.11.x):

1. ``POST_ENV_PREFLIGHT`` (after ``build_process_env``, before services start):
   - ``telemetry_credentials`` (``instance_upgrades.telemetry_credentials``): ensures
     upgraded instances receive ``ACTIVITY_COLLECTOR_AGENT_QUERY_TOKEN``.
   - ``mcp_legacy_sse_cleanup`` (``instance_upgrades.mcp_legacy_sse_cleanup``):
     archives saved legacy-SSE MCP connection records before startup and notifies admins.
"""

from __future__ import annotations

import logging
from typing import Final

from ua_kernel.ports.upgrades import (
    UPGRADE_PHASE_ORDER,
    UpgradePhase,
    UpgradeRegistryPort,
    UpgradeStep,
    UpgradeStepContext,
    UpgradeStepResult,
)

LOGGER = logging.getLogger(__name__)


class TelemetryCredentialsUpgradeStep:
    """POST_ENV_PREFLIGHT step ensuring upgraded instances receive ``ACTIVITY_COLLECTOR_AGENT_QUERY_TOKEN``."""

    step_id: Final[str] = "telemetry_credentials"
    phase: Final[UpgradePhase] = UpgradePhase.POST_ENV_PREFLIGHT
    source_module: Final[str] = "telemetry_credentials"

    def is_pending(self, context: UpgradeStepContext) -> bool:
        return context.config is not None and context.inherited_env is not None

    def run(self, context: UpgradeStepContext) -> UpgradeStepResult:
        if context.config is None or context.inherited_env is None:
            return UpgradeStepResult(step_id=self.step_id, phase=self.phase, status="skipped")
        from instance_upgrades.telemetry_credentials import ensure_agent_query_token_for_launch

        wrote = ensure_agent_query_token_for_launch(
            context.config,
            context.env_path,
            context.inherited_env,
            logger=context.logger or LOGGER,
        )
        return UpgradeStepResult(
            step_id=self.step_id,
            phase=self.phase,
            status="applied" if wrote else "done",
        )


class McpLegacySseCleanupUpgradeStep:
    """POST_ENV_PREFLIGHT step retiring saved legacy-SSE MCP connection records before startup."""

    step_id: Final[str] = "mcp_legacy_sse_cleanup"
    phase: Final[UpgradePhase] = UpgradePhase.POST_ENV_PREFLIGHT
    source_module: Final[str] = "mcp_legacy_sse_cleanup"

    def is_pending(self, context: UpgradeStepContext) -> bool:
        return context.config is not None

    def run(self, context: UpgradeStepContext) -> UpgradeStepResult:
        if context.config is None:
            return UpgradeStepResult(step_id=self.step_id, phase=self.phase, status="skipped")
        from instance_upgrades.mcp_legacy_sse_cleanup import (
            retire_legacy_sse_mcp_records_for_launch,
        )

        archived = retire_legacy_sse_mcp_records_for_launch(
            context.config,
            env=context.inherited_env,
            logger=context.logger or LOGGER,
        )
        return UpgradeStepResult(
            step_id=self.step_id,
            phase=self.phase,
            status="applied" if archived else "done",
            data=archived,
        )


_ORDERED_STEPS: tuple[UpgradeStep, ...] = (
    TelemetryCredentialsUpgradeStep(),
    McpLegacySseCleanupUpgradeStep(),
)


class InstanceUpgradeRegistry:
    """Phase-keyed implementation of ``UpgradeRegistryPort`` (DP10)."""

    def __init__(self, steps: tuple[UpgradeStep, ...] = _ORDERED_STEPS) -> None:
        by_phase: dict[UpgradePhase, list[UpgradeStep]] = {phase: [] for phase in UPGRADE_PHASE_ORDER}
        by_id: dict[str, UpgradeStep] = {}
        for step in steps:
            if step.step_id in by_id:
                raise ValueError(f"Duplicate upgrade step id {step.step_id!r}")
            by_id[step.step_id] = step
            by_phase[step.phase].append(step)
        self._by_phase: dict[UpgradePhase, tuple[UpgradeStep, ...]] = {
            phase: tuple(items) for phase, items in by_phase.items()
        }
        self._by_id: dict[str, UpgradeStep] = by_id

    def steps_for_phase(self, phase: UpgradePhase) -> tuple[UpgradeStep, ...]:
        return self._by_phase[phase]

    def step_by_id(self, step_id: str) -> UpgradeStep:
        return self._by_id[step_id]


_DEFAULT_REGISTRY: Final[InstanceUpgradeRegistry] = InstanceUpgradeRegistry()


def default_upgrade_registry() -> UpgradeRegistryPort:
    """Return the singleton phase-keyed registry of all active instance upgrade steps."""
    return _DEFAULT_REGISTRY


__all__ = [
    "InstanceUpgradeRegistry",
    "McpLegacySseCleanupUpgradeStep",
    "TelemetryCredentialsUpgradeStep",
    "default_upgrade_registry",
]
