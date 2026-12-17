"""Golden phase-order and child-process-execution tests for P30 InstanceUpgradeSteps (C04)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from instance_upgrades.registry import InstanceUpgradeRegistry, default_upgrade_registry
from ua_kernel.ports.upgrades import UPGRADE_PHASE_ORDER, UpgradePhase, UpgradeStepContext


def test_default_upgrade_registry_preserves_exact_golden_phase_order() -> None:
    """Every active upgrade module is registered in its exact historical phase and order (C04)."""
    registry = default_upgrade_registry()
    ordered_by_phase = {
        phase: tuple(step.step_id for step in registry.steps_for_phase(phase))
        for phase in UPGRADE_PHASE_ORDER
    }
    assert ordered_by_phase == {
        UpgradePhase.EARLY_PREFLIGHT: ("protocol1_ids", "nats_auth_cleanup"),
        UpgradePhase.POST_ENV_PREFLIGHT: ("telemetry_credentials",),
        UpgradePhase.POST_AUTHORITY: ("authority_tokens", "gateway_work"),
        UpgradePhase.PRE_TEAM_START: ("adapter_host_files",),
    }

    # Every production module under instance_upgrades/ (except __init__, _ports, registry) is registered.
    upgrades_dir = Path(__file__).resolve().parents[1] / "instance_upgrades"
    step_modules = {
        p.stem
        for p in upgrades_dir.glob("*.py")
        if p.stem not in {"__init__", "_ports", "registry"}
    }
    registered_ids = {
        step_id for step_ids in ordered_by_phase.values() for step_id in step_ids
    }
    assert registered_ids == step_modules

    for step_id in registered_ids:
        assert registry.step_by_id(step_id).step_id == step_id

    with pytest.raises(KeyError):
        registry.step_by_id("nonexistent_upgrade_step")


def test_post_authority_and_pre_team_start_steps_preserve_child_process_commands(
    tmp_path: Path,
) -> None:
    """Child-process upgrade steps emit exact assistant_cli upgrade commands and honor completion markers."""
    from runtime_settings.instance_config import GatewayInstanceConfig

    instance_root = tmp_path / "inst"
    instance_root.mkdir()
    config = GatewayInstanceConfig.create(
        instance_name="upgrade-test",
        instance_root=str(instance_root),
        team_id="test_team",
        timezone="UTC",
    )
    config_path = instance_root / "instance_config.yaml"
    config.save(config_path)

    registry = default_upgrade_registry()
    env = {"TEAM_INSTANCE_ROOT": str(instance_root)}
    ctx = UpgradeStepContext(
        config=config,
        config_path=config_path,
        inherited_env=env,
        gateway_env=env,
        python_executable="/usr/bin/python-test",
        allow_unverifiable=True,
    )

    auth_res = registry.step_by_id("authority_tokens").run(ctx)
    assert auth_res.phase is UpgradePhase.POST_AUTHORITY
    assert auth_res.status == "child_process"
    assert auth_res.child_command is not None
    assert auth_res.child_command[0] == "/usr/bin/python-test"
    assert auth_res.child_command[3:7] == ("upgrade", "authority-tokens", "--config", str(config_path))
    assert "--allow-unverifiable" in auth_res.child_command

    gw_res = registry.step_by_id("gateway_work").run(ctx)
    assert gw_res.phase is UpgradePhase.POST_AUTHORITY
    assert gw_res.status == "child_process"
    assert gw_res.child_command is not None
    assert gw_res.child_command[3:7] == ("upgrade", "gateway-work", "--config", str(config_path))

    adapter_step = registry.step_by_id("adapter_host_files")
    assert adapter_step.is_pending(ctx) is True
    adapter_res = adapter_step.run(ctx)
    assert adapter_res.phase is UpgradePhase.PRE_TEAM_START
    assert adapter_res.status == "child_process"
    assert adapter_res.child_label == "upgrade step for adapter-host files"
    assert adapter_res.child_command is not None
    assert adapter_res.child_command[3:7] == ("upgrade", "adapter-host-files", "--config", str(config_path))

    # Once the completion marker exists, the step short-circuits with status='done' and no child command.
    marker = config.layout.adapter_host_files_upgrade_path
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text("done\n", encoding="utf-8")
    assert adapter_step.is_pending(ctx) is False
    done_res = adapter_step.run(ctx)
    assert done_res.status == "done"
    assert done_res.child_command is None


def test_instance_upgrade_registry_rejects_duplicate_step_ids() -> None:
    step = SimpleNamespace(
        step_id="dup",
        phase=UpgradePhase.EARLY_PREFLIGHT,
        is_pending=lambda _ctx: False,
        run=lambda _ctx: None,
    )
    with pytest.raises(ValueError, match="Duplicate upgrade step id"):
        InstanceUpgradeRegistry((step, step))  # type: ignore[arg-type]
