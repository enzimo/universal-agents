"""Golden phase-order, single-path launcher, and unfinished-import guard tests for instance_upgrades.registry."""

from __future__ import annotations

import ast
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from instance_upgrades.registry import InstanceUpgradeRegistry, default_upgrade_registry
from ua_kernel.ports.upgrades import UPGRADE_PHASE_ORDER, UpgradePhase

REPO_ROOT = Path(__file__).resolve().parents[1]

# Pinned set of non-step public functions in instance_upgrades/registry.py.
# Adding any new upgrade helper instead of a registered UpgradeStep fails this guard.
PINNED_REGISTRY_PUBLIC_FUNCTIONS: frozenset[str] = frozenset(
    {
        "default_upgrade_registry",
    }
)


def _make_config(tmp_path: Path, *, team_id: str = "test_team"):
    from runtime_settings.instance_config import GatewayInstanceConfig

    instance_root = tmp_path / "inst"
    instance_root.mkdir(parents=True, exist_ok=True)
    config = GatewayInstanceConfig.create(
        instance_name="upgrade-test",
        instance_root=str(instance_root),
        team_id=team_id,
        timezone="UTC",
    )
    config_path = instance_root / "instance_config.yaml"
    config.save(config_path)
    return config, config_path


def test_default_upgrade_registry_preserves_exact_golden_phase_order() -> None:
    """Every active upgrade step is registered in its exact production phase and order."""
    registry = default_upgrade_registry()
    ordered_by_phase = {
        phase: tuple(step.step_id for step in registry.steps_for_phase(phase))
        for phase in UPGRADE_PHASE_ORDER
    }
    assert ordered_by_phase == {
        UpgradePhase.EARLY_PREFLIGHT: (),
        UpgradePhase.PRE_ENV_PREFLIGHT: (),
        UpgradePhase.POST_ENV_PREFLIGHT: (
            "telemetry_credentials",
            "mcp_legacy_sse_cleanup",
        ),
        UpgradePhase.POST_AUTHORITY: (),
        UpgradePhase.PRE_TEAM_START: (),
    }

    # Every production module under instance_upgrades/ (except __init__, _ports, registry)
    # must be backed by at least one registered step via source_module.
    upgrades_dir = REPO_ROOT / "instance_upgrades"
    step_modules = {
        p.stem
        for p in upgrades_dir.glob("*.py")
        if p.stem not in {"__init__", "_ports", "registry"}
    }
    covered_modules = {
        step.source_module
        for phase in UPGRADE_PHASE_ORDER
        for step in registry.steps_for_phase(phase)
    }
    assert covered_modules == step_modules

    registered_ids = {
        step_id for step_ids in ordered_by_phase.values() for step_id in step_ids
    }
    for step_id in registered_ids:
        assert registry.step_by_id(step_id).step_id == step_id

    with pytest.raises(KeyError):
        registry.step_by_id("nonexistent_upgrade_step")


def test_launchers_use_registry_only_and_registry_surface_is_pinned() -> None:
    """Launchers never import instance_upgrades submodules directly, registry stays subprocess-free, and exports are pinned."""
    for launcher_rel in ("docker/launch_headless.py", "docker/run_bundle.py"):
        tree = ast.parse((REPO_ROOT / launcher_rel).read_text(encoding="utf-8"), filename=launcher_rel)
        direct_submodules: list[str] = []
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("instance_upgrades."):
                if node.module != "instance_upgrades.registry":
                    direct_submodules.append(node.module)
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.startswith("instance_upgrades.") and alias.name != "instance_upgrades.registry":
                        direct_submodules.append(alias.name)
        assert direct_submodules == [], f"{launcher_rel} still directly imports {direct_submodules}"

    registry_tree = ast.parse(
        (REPO_ROOT / "instance_upgrades/registry.py").read_text(encoding="utf-8"),
        filename="instance_upgrades/registry.py",
    )
    imported_roots: set[str] = set()
    for node in ast.walk(registry_tree):
        if isinstance(node, ast.Import):
            imported_roots.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported_roots.add(node.module.split(".")[0])
    assert "subprocess" not in imported_roots

    public_functions = {
        node.name
        for node in registry_tree.body
        if isinstance(node, ast.FunctionDef) and not node.name.startswith("_")
    }
    assert public_functions == PINNED_REGISTRY_PUBLIC_FUNCTIONS


def test_run_bundle_and_launch_headless_refuse_unfinished_import_before_mutating_config(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Both launchers refuse an unfinished team import before rewriting instance_config.yaml."""
    import docker.launch_headless as launch_headless
    import docker.run_bundle as run_bundle

    config, config_path = _make_config(tmp_path)
    import_marker = config.layout.team_import_marker_path
    import_marker.parent.mkdir(parents=True, exist_ok=True)
    import_marker.write_text("{}\n", encoding="utf-8")
    original_config = config_path.read_text(encoding="utf-8")

    refusal = run_bundle.prepare_bundle_config(config, {})
    assert refusal is not None and refusal.startswith("event=team_import_unfinished")
    assert config_path.read_text(encoding="utf-8") == original_config

    monkeypatch.setattr(sys, "argv", ["launch_headless.py", "--config", str(config_path)])
    assert launch_headless.main() == 2
    assert config_path.read_text(encoding="utf-8") == original_config


def test_instance_upgrade_registry_rejects_duplicate_step_ids() -> None:
    step = SimpleNamespace(
        step_id="dup",
        phase=UpgradePhase.EARLY_PREFLIGHT,
        source_module="dup",
        is_pending=lambda _ctx: False,
        run=lambda _ctx: None,
    )
    with pytest.raises(ValueError, match="Duplicate upgrade step id"):
        InstanceUpgradeRegistry((step, step))  # type: ignore[arg-type]


def test_telemetry_credentials_propagates_file_companion_and_ignores_blank_raw_token(
    tmp_path: Path,
) -> None:
    """When team.env sets ACTIVITY_COLLECTOR_AGENT_QUERY_TOKEN_FILE, propagate it into inherited_env."""
    from instance_upgrades.telemetry_credentials import ensure_agent_query_token_for_launch
    from internal_credentials import parse_env_file

    config, _config_path = _make_config(tmp_path)
    env_path = config.instance_root_path / "team.env"
    env_path.write_text(
        "ACTIVITY_COLLECTOR_USER_TOKEN=acu_existing\n"
        "ACTIVITY_COLLECTOR_AGENT_QUERY_TOKEN_FILE=/run/secrets/acq_token\n",
        encoding="utf-8",
    )
    inherited: dict[str, str] = {"ACTIVITY_COLLECTOR_USER_TOKEN": "acu_existing"}
    assert ensure_agent_query_token_for_launch(config, env_path, inherited) is False
    assert inherited.get("ACTIVITY_COLLECTOR_AGENT_QUERY_TOKEN_FILE") == "/run/secrets/acq_token"
    assert "ACTIVITY_COLLECTOR_AGENT_QUERY_TOKEN" not in inherited
    assert "ACTIVITY_COLLECTOR_AGENT_QUERY_TOKEN" not in parse_env_file(env_path)

    # Whitespace-only raw token alongside a valid _FILE entry must propagate _FILE, not blanks.
    env_path_blank = config.instance_root_path / "team_blank.env"
    env_path_blank.write_text(
        "ACTIVITY_COLLECTOR_USER_TOKEN=acu_existing\n"
        "ACTIVITY_COLLECTOR_AGENT_QUERY_TOKEN=   \n"
        "ACTIVITY_COLLECTOR_AGENT_QUERY_TOKEN_FILE=/run/secrets/acq_token_2\n",
        encoding="utf-8",
    )
    inherited_blank: dict[str, str] = {"ACTIVITY_COLLECTOR_USER_TOKEN": "acu_existing"}
    assert ensure_agent_query_token_for_launch(config, env_path_blank, inherited_blank) is False
    assert inherited_blank.get("ACTIVITY_COLLECTOR_AGENT_QUERY_TOKEN_FILE") == "/run/secrets/acq_token_2"
    assert "ACTIVITY_COLLECTOR_AGENT_QUERY_TOKEN" not in inherited_blank
