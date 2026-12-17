"""Phase-keyed registry wrapping all 6 one-time ``instance_upgrades`` steps (P30, C04).

Preserves the exact historical phase order and child-process execution boundaries:

1. ``EARLY_PREFLIGHT`` (before config/env upgrade):
   - ``protocol1_ids`` (``instance_upgrades.protocol1_ids``)
   - ``nats_auth_cleanup`` (``instance_upgrades.nats_auth_cleanup``)
2. ``POST_ENV_PREFLIGHT`` (after ``build_process_env``, before services start):
   - ``telemetry_credentials`` (``instance_upgrades.telemetry_credentials``)
3. ``POST_AUTHORITY`` (after ``installation-authority`` is ready, before team services/agents/gateway):
   - ``authority_tokens`` (``instance_upgrades.authority_tokens`` -> ``assistant_cli upgrade authority-tokens``)
   - ``gateway_work`` (``instance_upgrades.gateway_work`` -> ``assistant_cli upgrade gateway-work``)
4. ``PRE_TEAM_START`` (after broker is ready, before gateway/adapter-host/agents):
   - ``adapter_host_files`` (``instance_upgrades.adapter_host_files`` -> ``assistant_cli upgrade adapter-host-files``)
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Final

from ua_kernel.ports.upgrades import (
    UPGRADE_PHASE_ORDER,
    UpgradePhase,
    UpgradeRegistryPort,
    UpgradeStep,
    UpgradeStepContext,
    UpgradeStepResult,
)

REPO_ROOT: Final[Path] = Path(__file__).resolve().parents[1]
LOGGER = logging.getLogger(__name__)


def _upgrade_cli_command(
    subcommand: str,
    *,
    config_path: Path,
    python_executable: str | None = None,
    extra_args: tuple[str, ...] = (),
) -> tuple[str, ...]:
    return (
        python_executable or sys.executable,
        "-u",
        str(REPO_ROOT / "assistant_cli.py"),
        "upgrade",
        subcommand,
        "--config",
        str(config_path),
        *extra_args,
    )


class Protocol1IdsUpgradeStep:
    """EARLY_PREFLIGHT step verifying all persisted IDs fit Protocol 1 caps."""

    step_id: Final[str] = "protocol1_ids"
    phase: Final[UpgradePhase] = UpgradePhase.EARLY_PREFLIGHT

    def is_pending(self, context: UpgradeStepContext) -> bool:
        if context.config is None:
            return False
        from instance_upgrades.protocol1_ids import check_due

        return bool(check_due(context.config))

    def run(self, context: UpgradeStepContext) -> UpgradeStepResult:
        if context.config is None:
            return UpgradeStepResult(step_id=self.step_id, phase=self.phase, status="skipped")
        from instance_upgrades.protocol1_ids import check_due

        status = "pending" if check_due(context.config) else "done"
        return UpgradeStepResult(step_id=self.step_id, phase=self.phase, status=status)


class NatsAuthCleanupUpgradeStep:
    """EARLY_PREFLIGHT step inspecting/cleaning retired NATS shared-login env vars."""

    step_id: Final[str] = "nats_auth_cleanup"
    phase: Final[UpgradePhase] = UpgradePhase.EARLY_PREFLIGHT

    def is_pending(self, context: UpgradeStepContext) -> bool:
        return context.config_path is not None

    def run(self, context: UpgradeStepContext) -> UpgradeStepResult:
        if context.config_path is None:
            return UpgradeStepResult(step_id=self.step_id, phase=self.phase, status="skipped")
        from internal_credentials import parse_env_file
        from instance_upgrades.nats_auth_cleanup import (
            cleanup_bundled_nats_auth_env_file,
            inspect_early_nats_auth,
            strip_bundled_ambient_nats_auth_env,
        )
        from ua_kernel.secrets_source import resolve_launch_env_file_path

        env = context.inherited_env if context.inherited_env is not None else {}
        log = context.logger or LOGGER

        def _resolve_env(cfg: object, explicit: str | None) -> Path | None:
            raw_root = getattr(cfg, "instance_root_path", None)
            if raw_root is None:
                return None
            launch = getattr(cfg, "launch", None)
            return resolve_launch_env_file_path(
                secrets_source=getattr(launch, "secrets_source", None),
                explicit_env_path=explicit,
                configured_env_file_path=getattr(launch, "env_file_path", None),
                instance_root=Path(raw_root),
            )

        def _load_env(path: Path | None) -> dict[str, str]:
            return dict(parse_env_file(path)) if path is not None and path.is_file() else {}

        inspection = inspect_early_nats_auth(
            context.config_path,
            str(context.env_path) if context.env_path is not None else None,
            env_resolver=_resolve_env,
            env_loader=_load_env,
            environ=env,
            config=context.config,
        )
        if inspection.bundled_local_nats:
            if inspection.env_file_path is not None:
                cleanup_bundled_nats_auth_env_file(inspection.env_file_path, logger=log)
            strip_bundled_ambient_nats_auth_env(env, logger=log)
        return UpgradeStepResult(step_id=self.step_id, phase=self.phase, status="applied")


class TelemetryCredentialsUpgradeStep:
    """POST_ENV_PREFLIGHT step ensuring upgraded instances receive ``ACTIVITY_COLLECTOR_AGENT_QUERY_TOKEN``."""

    step_id: Final[str] = "telemetry_credentials"
    phase: Final[UpgradePhase] = UpgradePhase.POST_ENV_PREFLIGHT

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


class AuthorityTokensUpgradeStep:
    """POST_AUTHORITY step converting legacy 0.9.x authority tokens in a one-shot child process."""

    step_id: Final[str] = "authority_tokens"
    phase: Final[UpgradePhase] = UpgradePhase.POST_AUTHORITY

    def is_pending(self, context: UpgradeStepContext) -> bool:
        if context.config is None:
            return False
        from instance_upgrades.authority_tokens import (
            authority_tokens_upgrade_done,
            has_pending_authority_token_report,
        )

        return bool(
            not authority_tokens_upgrade_done(context.config)
            or has_pending_authority_token_report(context.config)
        )

    def run(self, context: UpgradeStepContext) -> UpgradeStepResult:
        if context.config is None or context.config_path is None:
            return UpgradeStepResult(step_id=self.step_id, phase=self.phase, status="skipped")
        if not self.is_pending(context):
            return UpgradeStepResult(step_id=self.step_id, phase=self.phase, status="done")
        extra = ("--allow-unverifiable",) if context.allow_unverifiable else ()
        return UpgradeStepResult(
            step_id=self.step_id,
            phase=self.phase,
            status="child_process",
            child_label="upgrade step for authority tokens",
            child_command=_upgrade_cli_command(
                "authority-tokens",
                config_path=context.config_path,
                python_executable=context.python_executable,
                extra_args=extra,
            ),
            child_env=context.inherited_env,
        )


class GatewayWorkUpgradeStep:
    """POST_AUTHORITY step migrating legacy gateway work in a one-shot child process."""

    step_id: Final[str] = "gateway_work"
    phase: Final[UpgradePhase] = UpgradePhase.POST_AUTHORITY

    def is_pending(self, context: UpgradeStepContext) -> bool:
        if context.config is None:
            return False
        from instance_upgrades.gateway_work import (
            gateway_work_upgrade_done,
            has_pending_gateway_work_report,
        )

        return bool(
            not gateway_work_upgrade_done(context.config)
            or has_pending_gateway_work_report(context.config)
        )

    def run(self, context: UpgradeStepContext) -> UpgradeStepResult:
        if context.config is None or context.config_path is None:
            return UpgradeStepResult(step_id=self.step_id, phase=self.phase, status="skipped")
        if not self.is_pending(context):
            return UpgradeStepResult(step_id=self.step_id, phase=self.phase, status="done")
        return UpgradeStepResult(
            step_id=self.step_id,
            phase=self.phase,
            status="child_process",
            child_label="upgrade step for gateway work",
            child_command=_upgrade_cli_command(
                "gateway-work",
                config_path=context.config_path,
                python_executable=context.python_executable,
            ),
            child_env=context.inherited_env,
        )


class AdapterHostFilesUpgradeStep:
    """PRE_TEAM_START step moving legacy adapter-host chat uploads in a one-shot child process."""

    step_id: Final[str] = "adapter_host_files"
    phase: Final[UpgradePhase] = UpgradePhase.PRE_TEAM_START

    def is_pending(self, context: UpgradeStepContext) -> bool:
        if context.config is None:
            return False
        return not bool(context.config.layout.adapter_host_files_upgrade_path.is_file())

    def run(self, context: UpgradeStepContext) -> UpgradeStepResult:
        if context.config is None or context.config_path is None:
            return UpgradeStepResult(step_id=self.step_id, phase=self.phase, status="skipped")
        if not self.is_pending(context):
            return UpgradeStepResult(step_id=self.step_id, phase=self.phase, status="done")
        return UpgradeStepResult(
            step_id=self.step_id,
            phase=self.phase,
            status="child_process",
            child_label="upgrade step for adapter-host files",
            child_command=_upgrade_cli_command(
                "adapter-host-files",
                config_path=context.config_path,
                python_executable=context.python_executable,
            ),
            child_env=context.gateway_env,
        )


_ORDERED_STEPS: tuple[UpgradeStep, ...] = (
    Protocol1IdsUpgradeStep(),
    NatsAuthCleanupUpgradeStep(),
    TelemetryCredentialsUpgradeStep(),
    AuthorityTokensUpgradeStep(),
    GatewayWorkUpgradeStep(),
    AdapterHostFilesUpgradeStep(),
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
    "AdapterHostFilesUpgradeStep",
    "AuthorityTokensUpgradeStep",
    "GatewayWorkUpgradeStep",
    "InstanceUpgradeRegistry",
    "NatsAuthCleanupUpgradeStep",
    "Protocol1IdsUpgradeStep",
    "TelemetryCredentialsUpgradeStep",
    "default_upgrade_registry",
]
