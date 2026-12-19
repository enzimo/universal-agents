"""Phase-keyed registry executing all one-time ``instance_upgrades`` steps (P30, C04, C25, C28-C30).

Every launcher (``docker/launch_headless.py`` and ``docker/run_bundle.py``) drives its
upgrade phases exclusively through this registry — there is no second parallel path.
OS child-process spawning remains in the launcher via ``UpgradeStepContext.run_child`` so
``instance_upgrades.registry`` never imports ``subprocess`` (A4).

Exact phase order and execution boundaries:

1. ``EARLY_PREFLIGHT`` (before config/env upgrade):
   - ``nats_auth_inspect`` (``instance_upgrades.nats_auth_cleanup.inspect_early_nats_auth``):
     classifies bundled vs external NATS and refuses retired external NATS auth fail-closed
     before any disk mutation.
   - ``protocol1_ids`` (``instance_upgrades.protocol1_ids``): runs ``require_finished_import``
     before ``check_due`` (refusing half-imported bundles before any ``team.env`` or config write),
     then verifies every persisted ID fits Protocol 1 caps using ``allow_bundled_nats_auth_cleanup``
     from ``nats_auth_inspect`` before anything on disk changes.
   - ``nats_auth_env_file_cleanup`` (``instance_upgrades.nats_auth_cleanup``): runs only after
     ``protocol1_ids`` passes and only for bundled NATS, removing retired NATS auth lines from
     ``team.env`` in place right before the configuration file upgrade.
   - ``nats_auth_ambient_strip`` (``instance_upgrades.nats_auth_cleanup``): mutates only the
     in-memory environment mapping to strip retired ambient NATS auth vars for bundled NATS
     (runs after config upgrade in ``docker/launch_headless.py`` and earlier on ``ambient_env``
     in ``docker/run_bundle.py`` before ``build_process_env``).
2. ``PRE_ENV_PREFLIGHT`` (after config load, before ``build_process_env``):
   - ``authority_signing_key_self_heal`` (``instance_upgrades.authority_tokens``): when the
     0.10 authority-tokens upgrade marker is already complete with no pending report, removes
     retired 0.9 signing-key lines from ``team.env`` and strips ambient signing-key vars before
     ``build_process_env`` runs; returns completion boolean in ``result.data``.
   - Ordering contract: ``docker/run_bundle.py`` runs this phase in ``main()`` before
     ``protocol1_ids`` (which needs bundled PostgreSQL), so every ``PRE_ENV_PREFLIGHT`` step
     must be safe before the id check: gate it on a record that only a passed check can
     produce, such as the authority-tokens marker.
3. ``POST_ENV_PREFLIGHT`` (after ``build_process_env``, before services start):
   - ``telemetry_credentials`` (``instance_upgrades.telemetry_credentials``).
   - ``mcp_legacy_sse_cleanup`` (``instance_upgrades.mcp_legacy_sse_cleanup``):
     archives saved legacy-SSE MCP connection records before startup and notifies admins.
4. ``POST_AUTHORITY`` (prepared after ``build_process_env``; hooks run after
   ``installation-authority`` is ready and before ``team-services``/agents/gateway start;
   returns only ``hook`` and leaves ``child_command``/``child_env`` as ``None`` so retired
   signing secrets never travel outside the one-shot hook closure):
   - ``authority_tokens`` (``instance_upgrades.authority_tokens``): rejects removed signing
     keys when already complete, converts in-process when no legacy 0.9.x rows exist, or
     isolates removed signing keys from ``inherited_env`` into a one-shot
     ``assistant_cli upgrade authority-tokens`` child hook and cleans ``team.env`` on completion.
   - ``gateway_work`` (``instance_upgrades.gateway_work``): marks fresh installs in-process
     without NATS, or returns a one-shot ``assistant_cli upgrade gateway-work`` child hook.
5. ``PRE_TEAM_START`` (after broker is ready, before gateway/adapter-host/agents):
   - ``adapter_host_files`` (``instance_upgrades.adapter_host_files`` -> one-shot
     ``assistant_cli upgrade adapter-host-files`` child task).

Named read-only pre-config-load helpers (pinned by ``tests/test_instance_upgrade_registry.py``):
- ``precheck_bundle_early_nats_auth``: raw YAML/env policy precheck before bundle config load.
- ``load_saved_config_for_protocol1_check``: in-memory config load without on-disk upgrade.
"""

from __future__ import annotations

import logging
import os
import sys
from collections.abc import Callable, Mapping, MutableMapping
from pathlib import Path
from typing import Any, Final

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
    cli_entrypoint: Path | None = None,
    extra_args: tuple[str, ...] = (),
) -> tuple[str, ...]:
    entrypoint = cli_entrypoint if cli_entrypoint is not None else (REPO_ROOT / "assistant_cli.py")
    return (
        python_executable or sys.executable,
        "-u",
        str(entrypoint),
        "upgrade",
        subcommand,
        "--config",
        str(config_path),
        *extra_args,
    )


def _default_env_resolver(cfg: object, explicit: str | None) -> Path | None:
    from ua_kernel.secrets_source import resolve_launch_env_file_path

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


def _default_env_loader(path: Path | None) -> dict[str, str]:
    from internal_credentials import parse_env_file

    return dict(parse_env_file(path)) if path is not None and path.is_file() else {}


def _strip_removed_signing_keys(env: MutableMapping[str, str]) -> dict[str, str]:
    """Remove legacy task-context signing keys (and _FILE variants) from ``env`` and return what was removed."""

    from runtime_settings.security import removed_signing_key_env_names

    extracted: dict[str, str] = {}
    for key in removed_signing_key_env_names():
        value = env.pop(key, None)
        if value is not None:
            extracted[key] = value
    return extracted


def _format_unreadable_settings_refusal(config_path: Path, exc: BaseException) -> str:
    from instance_upgrades.protocol1_ids import CHECK_FAILED_EVENT

    return (
        f"The check that every id fits protocol 1 could not read the settings in {config_path}, "
        f"so nothing was changed (event={CHECK_FAILED_EVENT}): {exc}"
    )


def _format_protocol1_id_refusal(
    config: Any,
    find_store: Callable[[], Any],
    *,
    allow_bundled_nats_auth_cleanup: bool,
) -> str | None:
    from instance_upgrades.protocol1_ids import CHECK_FAILED_EVENT, check_ids_before_upgrade
    from team_transfer.id_caps import Protocol1IdCheckFailed
    from team_transfer.runtime_guard import IMPORT_UNFINISHED_EVENT
    from ua_kernel.transfer.errors import TransferError

    try:
        return check_ids_before_upgrade(
            config,
            find_store,
            allow_bundled_nats_auth_cleanup=allow_bundled_nats_auth_cleanup,
        )
    except TransferError as exc:
        return f"event={IMPORT_UNFINISHED_EVENT} {exc}"
    except (Protocol1IdCheckFailed, ValueError) as exc:
        return (
            "The check that every id fits protocol 1 could not finish, so nothing was changed "
            f"(event={CHECK_FAILED_EVENT}): {exc}"
        )


def precheck_bundle_early_nats_auth(
    config_path: Path,
    explicit_env_path: str | None,
    *,
    env_loader: Callable[[Path | None], dict[str, str]],
) -> None:
    """Pre-check raw saved YAML and env NATS auth/TLS policy before loading config in ``run_bundle``."""

    from instance_upgrades.nats_auth_cleanup import precheck_early_nats_auth

    precheck_early_nats_auth(
        config_path,
        explicit_env_path,
        env_loader=env_loader,
    )


def load_saved_config_for_protocol1_check(
    config_path: Path,
    *,
    allow_bundled_nats_auth_cleanup: bool = False,
) -> Any:
    """Load a saved instance config in memory without upgrading it on disk for Protocol 1 ID checks."""

    from instance_upgrades.protocol1_ids import load_saved_for_check

    return load_saved_for_check(
        config_path,
        allow_bundled_nats_auth_cleanup=allow_bundled_nats_auth_cleanup,
    )


class NatsAuthInspectUpgradeStep:
    """EARLY_PREFLIGHT step classifying bundled vs external NATS before any disk mutation."""

    step_id: Final[str] = "nats_auth_inspect"
    phase: Final[UpgradePhase] = UpgradePhase.EARLY_PREFLIGHT
    source_module: Final[str] = "nats_auth_cleanup"

    def is_pending(self, context: UpgradeStepContext) -> bool:
        return context.config_path is not None

    def run(self, context: UpgradeStepContext) -> UpgradeStepResult:
        if context.config_path is None:
            return UpgradeStepResult(step_id=self.step_id, phase=self.phase, status="skipped")
        from instance_upgrades.nats_auth_cleanup import inspect_early_nats_auth

        explicit_env = (
            context.explicit_env_path
            if context.explicit_env_path is not None
            else (str(context.env_path) if context.env_path is not None else None)
        )
        env_resolver = context.env_resolver if context.env_resolver is not None else _default_env_resolver
        env_loader = context.env_loader if context.env_loader is not None else _default_env_loader
        inspection = inspect_early_nats_auth(
            context.config_path,
            explicit_env,
            env_resolver=env_resolver,
            env_loader=env_loader,
            environ=context.inherited_env,
            config=context.config,
        )
        return UpgradeStepResult(
            step_id=self.step_id,
            phase=self.phase,
            status="inspected",
            data=inspection,
        )


class Protocol1IdsUpgradeStep:
    """EARLY_PREFLIGHT step verifying all persisted IDs fit Protocol 1 caps before anything changes.

    An unfinished team import (``team_import_marker_path``) is refused via
    ``require_finished_import`` before ``check_due`` in both ``launch_headless`` and
    ``run_bundle``, so even when an earlier ``protocol1_ids`` record already passed,
    ``run_bundle`` refuses cleanly without modifying ``team.env`` or ``instance_config.yaml``.
    """

    step_id: Final[str] = "protocol1_ids"
    phase: Final[UpgradePhase] = UpgradePhase.EARLY_PREFLIGHT
    source_module: Final[str] = "protocol1_ids"

    def is_pending(self, context: UpgradeStepContext) -> bool:
        if context.config is not None:
            from instance_upgrades.protocol1_ids import check_due

            return bool(
                check_due(
                    context.config,
                    allow_bundled_nats_auth_cleanup=context.allow_bundled_nats_auth_cleanup,
                )
            )
        return context.config_path is not None

    def run(self, context: UpgradeStepContext) -> UpgradeStepResult:
        allow_cleanup = context.allow_bundled_nats_auth_cleanup
        from instance_upgrades.protocol1_ids import check_due, load_saved_for_check
        from team_transfer.id_caps import Protocol1IdCheckFailed
        from team_transfer.runtime_guard import IMPORT_UNFINISHED_EVENT, require_finished_import
        from ua_kernel.transfer.errors import TransferError

        # Mode 1: caller already loaded the saved config and supplied a lazy find_store
        # (run_bundle.check_ids_then_upgrade_config).
        if context.config is not None:
            if context.find_store is None:
                raise RuntimeError("Protocol1IdsUpgradeStep requires context.find_store when context.config is set.")
            try:
                # A half-imported team is read by nothing, this check included (team_transfer.runtime_guard).
                require_finished_import(context.config.layout)
                due = check_due(
                    context.config,
                    allow_bundled_nats_auth_cleanup=allow_cleanup,
                )
            except TransferError as exc:
                return UpgradeStepResult(
                    step_id=self.step_id,
                    phase=self.phase,
                    status="refused",
                    refusal=f"event={IMPORT_UNFINISHED_EVENT} {exc}",
                )
            except ValueError as exc:
                return UpgradeStepResult(
                    step_id=self.step_id,
                    phase=self.phase,
                    status="refused",
                    refusal=_format_unreadable_settings_refusal(Path(context.config.config_path), exc),
                )
            if not due:
                return UpgradeStepResult(step_id=self.step_id, phase=self.phase, status="done")
            refusal = _format_protocol1_id_refusal(
                context.config,
                context.find_store,
                allow_bundled_nats_auth_cleanup=allow_cleanup,
            )
            return UpgradeStepResult(
                step_id=self.step_id,
                phase=self.phase,
                status="refused" if refusal else "done",
                refusal=refusal,
            )

        # Mode 2: launcher preflight from config_path before config upgrade
        # (launch_headless.check_protocol1_ids / main).
        if context.config_path is None:
            return UpgradeStepResult(step_id=self.step_id, phase=self.phase, status="skipped")

        config_path = context.config_path
        try:
            config = load_saved_for_check(
                config_path,
                allow_bundled_nats_auth_cleanup=allow_cleanup,
            )
            # A half-imported team is read by nothing, this check included (team_transfer.runtime_guard).
            require_finished_import(config.layout)
            if not check_due(
                config,
                allow_bundled_nats_auth_cleanup=allow_cleanup,
            ):
                return UpgradeStepResult(step_id=self.step_id, phase=self.phase, status="done")
        except TransferError as exc:
            return UpgradeStepResult(
                step_id=self.step_id,
                phase=self.phase,
                status="refused",
                refusal=f"event={IMPORT_UNFINISHED_EVENT} {exc}",
            )
        except ValueError as exc:
            return UpgradeStepResult(
                step_id=self.step_id,
                phase=self.phase,
                status="refused",
                refusal=_format_unreadable_settings_refusal(config_path, exc),
            )

        env_resolver = context.env_resolver if context.env_resolver is not None else _default_env_resolver
        env_loader = context.env_loader if context.env_loader is not None else _default_env_loader
        explicit_env = (
            context.explicit_env_path
            if context.explicit_env_path is not None
            else (str(context.env_path) if context.env_path is not None else None)
        )
        process_env: Mapping[str, str] = (
            context.inherited_env if context.inherited_env is not None else os.environ
        )

        def _find_store() -> Any:
            try:
                resolved_env_path = env_resolver(config, explicit_env)
                return config.resolve_manager_storage_settings(
                    env={**dict(env_loader(resolved_env_path)), **dict(process_env)}
                )
            except ValueError as exc:
                raise Protocol1IdCheckFailed(
                    f"The team's store could not be found from the settings in {config_path}: {exc}"
                ) from exc

        refusal = _format_protocol1_id_refusal(
            config,
            _find_store,
            allow_bundled_nats_auth_cleanup=allow_cleanup,
        )
        return UpgradeStepResult(
            step_id=self.step_id,
            phase=self.phase,
            status="refused" if refusal else "done",
            refusal=refusal,
        )


class NatsAuthEnvFileCleanupUpgradeStep:
    """EARLY_PREFLIGHT step removing retired NATS auth lines from ``team.env`` after ``protocol1_ids`` passes."""

    step_id: Final[str] = "nats_auth_env_file_cleanup"
    phase: Final[UpgradePhase] = UpgradePhase.EARLY_PREFLIGHT
    source_module: Final[str] = "nats_auth_cleanup"

    def is_pending(self, context: UpgradeStepContext) -> bool:
        return bool(context.allow_bundled_nats_auth_cleanup and context.env_path is not None)

    def run(self, context: UpgradeStepContext) -> UpgradeStepResult:
        if not context.allow_bundled_nats_auth_cleanup or context.env_path is None:
            return UpgradeStepResult(step_id=self.step_id, phase=self.phase, status="skipped")
        from instance_upgrades.nats_auth_cleanup import cleanup_bundled_nats_auth_env_file

        cleanup_bundled_nats_auth_env_file(context.env_path, logger=context.logger or LOGGER)
        return UpgradeStepResult(step_id=self.step_id, phase=self.phase, status="applied")


class NatsAuthAmbientStripUpgradeStep:
    """EARLY_PREFLIGHT step stripping retired ambient NATS auth vars from the in-memory environment."""

    step_id: Final[str] = "nats_auth_ambient_strip"
    phase: Final[UpgradePhase] = UpgradePhase.EARLY_PREFLIGHT
    source_module: Final[str] = "nats_auth_cleanup"

    def is_pending(self, context: UpgradeStepContext) -> bool:
        return bool(context.allow_bundled_nats_auth_cleanup and context.inherited_env is not None)

    def run(self, context: UpgradeStepContext) -> UpgradeStepResult:
        if not context.allow_bundled_nats_auth_cleanup or context.inherited_env is None:
            return UpgradeStepResult(step_id=self.step_id, phase=self.phase, status="skipped")
        from instance_upgrades.nats_auth_cleanup import strip_bundled_ambient_nats_auth_env

        strip_bundled_ambient_nats_auth_env(context.inherited_env, logger=context.logger or LOGGER)
        return UpgradeStepResult(step_id=self.step_id, phase=self.phase, status="applied")


class AuthoritySigningKeySelfHealUpgradeStep:
    """PRE_ENV_PREFLIGHT step self-healing retired 0.9 signing keys once authority-tokens upgrade is complete.

    0.9 -> 0.10 upgrade self-heal (removable once pre-0.10 upgrade steps retire): when the
    authority-tokens upgrade marker is already present and no conversion report is pending,
    remove retired signing-key lines from ``team.env`` and strip ambient container /
    Docker-secret signing-key vars with a warning before ``build_process_env`` runs.
    ``docker/run_bundle.py`` runs this phase in ``main()`` before ``protocol1_ids`` (which
    needs bundled PostgreSQL), so every ``PRE_ENV_PREFLIGHT`` step must be safe before the id
    check: gate it on a record that only a passed check can produce, such as the
    authority-tokens marker.
    """

    step_id: Final[str] = "authority_signing_key_self_heal"
    phase: Final[UpgradePhase] = UpgradePhase.PRE_ENV_PREFLIGHT
    source_module: Final[str] = "authority_tokens"

    def is_pending(self, context: UpgradeStepContext) -> bool:
        if context.config is None:
            return False
        from instance_upgrades.authority_tokens import (
            authority_tokens_upgrade_done,
            has_pending_authority_token_report,
        )

        return bool(
            authority_tokens_upgrade_done(context.config)
            and not has_pending_authority_token_report(context.config)
        )

    def run(self, context: UpgradeStepContext) -> UpgradeStepResult:
        if context.config is None:
            return UpgradeStepResult(step_id=self.step_id, phase=self.phase, status="skipped", data=False)
        from instance_upgrades.authority_tokens import (
            cleanup_removed_signing_key_env_file,
            strip_ambient_removed_signing_key_env,
        )

        complete = self.is_pending(context)
        if complete:
            log = context.logger or LOGGER
            cleanup_removed_signing_key_env_file(context.env_path, logger=log)
            if context.inherited_env is not None:
                strip_ambient_removed_signing_key_env(context.inherited_env, logger=log)
        return UpgradeStepResult(
            step_id=self.step_id,
            phase=self.phase,
            status="applied" if complete else "skipped",
            data=complete,
        )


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


class AuthorityTokensUpgradeStep:
    """POST_AUTHORITY step enforcing signing-key removal and converting legacy 0.9.x authority tokens."""

    step_id: Final[str] = "authority_tokens"
    phase: Final[UpgradePhase] = UpgradePhase.POST_AUTHORITY
    source_module: Final[str] = "authority_tokens"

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
        from instance_upgrades.authority_tokens import (
            authority_tokens_upgrade_done,
            cleanup_removed_signing_key_env_file,
            has_legacy_authority_records,
            has_pending_authority_token_report,
            upgrade_authority_tokens,
        )
        from runtime_settings.security import reject_removed_signing_key_env_vars

        config = context.config
        env_path = context.env_path
        inherited_env: MutableMapping[str, str] = (
            context.inherited_env if context.inherited_env is not None else {}
        )
        log = context.logger or LOGGER

        pending_report = has_pending_authority_token_report(config)
        if authority_tokens_upgrade_done(config) and not pending_report:
            reject_removed_signing_key_env_vars(inherited_env)
            return UpgradeStepResult(step_id=self.step_id, phase=self.phase, status="done")

        if not has_legacy_authority_records(config, env=inherited_env):
            legacy_keys = _strip_removed_signing_keys(inherited_env)
            upgrade_authority_tokens(config, env={**dict(inherited_env), **legacy_keys})
            if authority_tokens_upgrade_done(config) and not has_pending_authority_token_report(config):
                cleanup_removed_signing_key_env_file(env_path, logger=log)
            return UpgradeStepResult(step_id=self.step_id, phase=self.phase, status="applied_in_process")

        legacy_keys = _strip_removed_signing_keys(inherited_env)
        extra = ("--allow-unverifiable",) if context.allow_unverifiable else ()
        command = _upgrade_cli_command(
            "authority-tokens",
            config_path=context.config_path,
            python_executable=context.python_executable,
            cli_entrypoint=context.cli_entrypoint,
            extra_args=extra,
        )
        run_child = context.run_child

        def _run_authority_token_upgrade() -> None:
            if authority_tokens_upgrade_done(config) and not has_pending_authority_token_report(config):
                cleanup_removed_signing_key_env_file(env_path, logger=log)
                return
            if run_child is None:
                raise RuntimeError(
                    "Authority-token first-start conversion requires UpgradeStepContext.run_child."
                )
            # Pass the current inherited_env (which includes local NATS updates applied after
            # build_process_env) plus the isolated legacy signing/verify keys only to this
            # one-shot converter process.
            conversion_env = {**dict(inherited_env), **legacy_keys}
            log.info(
                "Running one-time authority-token conversion after installation authority is ready. "
                "event=authority_token_upgrade_start"
            )
            returncode = run_child(command, conversion_env)
            if returncode != 0:
                raise RuntimeError(
                    f"Authority-token first-start conversion exited with status {returncode}; "
                    "see the error above."
                )
            if authority_tokens_upgrade_done(config) and not has_pending_authority_token_report(config):
                cleanup_removed_signing_key_env_file(env_path, logger=log)

        # Keep child_command and child_env unset on POST_AUTHORITY results so retired signing
        # keys stay strictly inside the one-shot hook closure (C30).
        return UpgradeStepResult(
            step_id=self.step_id,
            phase=self.phase,
            status="child_process",
            child_label="upgrade step for authority tokens",
            hook=_run_authority_token_upgrade,
        )


class GatewayWorkUpgradeStep:
    """POST_AUTHORITY step migrating legacy gateway work (in-process on fresh installs, child otherwise)."""

    step_id: Final[str] = "gateway_work"
    phase: Final[UpgradePhase] = UpgradePhase.POST_AUTHORITY
    source_module: Final[str] = "gateway_work"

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
        from instance_upgrades.gateway_work import (
            gateway_work_upgrade_done,
            has_existing_instance_state,
            has_pending_gateway_work_report,
            upgrade_gateway_work,
        )

        config = context.config
        inherited_env: Mapping[str, str] = (
            context.inherited_env if context.inherited_env is not None else {}
        )
        log = context.logger or LOGGER

        pending_report = has_pending_gateway_work_report(config)
        if gateway_work_upgrade_done(config) and not pending_report:
            return UpgradeStepResult(step_id=self.step_id, phase=self.phase, status="done")

        if not pending_report and not has_existing_instance_state(config, env=inherited_env):
            upgrade_gateway_work(config, env=inherited_env, check_nats=False, mark_nats_clean=True)
            return UpgradeStepResult(step_id=self.step_id, phase=self.phase, status="applied_in_process")

        command = _upgrade_cli_command(
            "gateway-work",
            config_path=context.config_path,
            python_executable=context.python_executable,
            cli_entrypoint=context.cli_entrypoint,
        )
        run_child = context.run_child

        def _run_gateway_work_upgrade() -> None:
            if gateway_work_upgrade_done(config) and not has_pending_gateway_work_report(config):
                return
            if run_child is None:
                raise RuntimeError(
                    "Gateway-work first-start upgrade requires UpgradeStepContext.run_child."
                )
            log.info(
                "Running one-time gateway-work upgrade after installation authority is ready. "
                "event=gateway_work_upgrade_start"
            )
            returncode = run_child(command, dict(inherited_env))
            if returncode != 0:
                raise RuntimeError(
                    f"Gateway-work first-start upgrade exited with status {returncode}; "
                    "see the error above."
                )

        # Keep child_command and child_env unset on POST_AUTHORITY results; the launcher runs
        # only the returned hook after installation-authority is ready (C30).
        return UpgradeStepResult(
            step_id=self.step_id,
            phase=self.phase,
            status="child_process",
            child_label="upgrade step for gateway work",
            hook=_run_gateway_work_upgrade,
        )


class AdapterHostFilesUpgradeStep:
    """PRE_TEAM_START step moving legacy adapter-host chat uploads in a one-shot child process."""

    step_id: Final[str] = "adapter_host_files"
    phase: Final[UpgradePhase] = UpgradePhase.PRE_TEAM_START
    source_module: Final[str] = "adapter_host_files"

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
                cli_entrypoint=context.cli_entrypoint,
            ),
            child_env=context.gateway_env,
        )


_ORDERED_STEPS: tuple[UpgradeStep, ...] = (
    NatsAuthInspectUpgradeStep(),
    Protocol1IdsUpgradeStep(),
    NatsAuthEnvFileCleanupUpgradeStep(),
    NatsAuthAmbientStripUpgradeStep(),
    AuthoritySigningKeySelfHealUpgradeStep(),
    TelemetryCredentialsUpgradeStep(),
    McpLegacySseCleanupUpgradeStep(),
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
    "AuthoritySigningKeySelfHealUpgradeStep",
    "AuthorityTokensUpgradeStep",
    "GatewayWorkUpgradeStep",
    "InstanceUpgradeRegistry",
    "McpLegacySseCleanupUpgradeStep",
    "NatsAuthAmbientStripUpgradeStep",
    "NatsAuthEnvFileCleanupUpgradeStep",
    "NatsAuthInspectUpgradeStep",
    "Protocol1IdsUpgradeStep",
    "TelemetryCredentialsUpgradeStep",
    "default_upgrade_registry",
    "load_saved_config_for_protocol1_check",
    "precheck_bundle_early_nats_auth",
]
