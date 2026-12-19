"""Phase-keyed ``UpgradeStep`` Protocol and registry contract for in-place instance upgrades (P30, C04)."""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping, MutableMapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any, Protocol


class UpgradePhase(StrEnum):
    """Exact ordered startup phases in which one-time instance upgrade steps execute (C04, C29)."""

    EARLY_PREFLIGHT = "early_preflight"
    PRE_ENV_PREFLIGHT = "pre_env_preflight"
    POST_ENV_PREFLIGHT = "post_env_preflight"
    POST_AUTHORITY = "post_authority"
    PRE_TEAM_START = "pre_team_start"


UPGRADE_PHASE_ORDER: tuple[UpgradePhase, ...] = (
    UpgradePhase.EARLY_PREFLIGHT,
    UpgradePhase.PRE_ENV_PREFLIGHT,
    UpgradePhase.POST_ENV_PREFLIGHT,
    UpgradePhase.POST_AUTHORITY,
    UpgradePhase.PRE_TEAM_START,
)


@dataclass(frozen=True)
class UpgradeStepContext:
    """Typed execution inputs for one phase-keyed instance upgrade step."""

    config: Any = None
    config_path: Path | None = None
    env_path: Path | None = None
    explicit_env_path: str | None = None
    inherited_env: MutableMapping[str, str] | None = None
    gateway_env: Mapping[str, str] | None = None
    python_executable: str | None = None
    cli_entrypoint: Path | None = None
    allow_unverifiable: bool = False
    allow_bundled_nats_auth_cleanup: bool = False
    env_resolver: Callable[[Any, str | None], Path | None] | None = None
    env_loader: Callable[[Path | None], dict[str, str]] | None = None
    find_store: Callable[[], Any] | None = None
    run_child: Callable[[Sequence[str], Mapping[str, str]], int] | None = None
    logger: logging.Logger | None = None


@dataclass(frozen=True)
class UpgradeStepResult:
    """Outcome of running or planning one phase-keyed instance upgrade step."""

    step_id: str
    phase: UpgradePhase
    status: str
    child_label: str | None = None
    child_command: tuple[str, ...] | None = None
    child_env: Mapping[str, str] | None = None
    hook: Callable[[], None] | None = None
    refusal: str | None = None
    data: Any = None


class UpgradeStep(Protocol):
    """One phase-keyed in-place instance upgrade step (P30, <=10 members, zero private names)."""

    @property
    def step_id(self) -> str:
        """Stable identifier of this upgrade step."""

    @property
    def phase(self) -> UpgradePhase:
        """Startup phase in which this step runs."""

    @property
    def source_module(self) -> str:
        """Backing ``instance_upgrades`` module name for this upgrade step."""

    def is_pending(self, context: UpgradeStepContext) -> bool:
        """Return whether this step still has work to run for ``context``."""

    def run(self, context: UpgradeStepContext) -> UpgradeStepResult:
        """Execute this step (or build its child-process invocation/hook) for ``context``."""


class UpgradeRegistryPort(Protocol):
    """Phase-keyed registry of all active in-place instance upgrade steps (DP10)."""

    def steps_for_phase(self, phase: UpgradePhase) -> tuple[UpgradeStep, ...]:
        """Return the ordered tuple of upgrade steps registered for ``phase``."""

    def step_by_id(self, step_id: str) -> UpgradeStep:
        """Return the registered upgrade step with ``step_id`` or raise ``KeyError``."""


__all__ = [
    "UPGRADE_PHASE_ORDER",
    "UpgradePhase",
    "UpgradeRegistryPort",
    "UpgradeStep",
    "UpgradeStepContext",
    "UpgradeStepResult",
]
