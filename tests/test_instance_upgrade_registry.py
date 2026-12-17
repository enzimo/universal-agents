"""Golden phase-order, single-path launcher, fresh-install, and 0.9.x upgrade tests for P30 (C04, C25)."""

from __future__ import annotations

import ast
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import SimpleNamespace

import pytest

from instance_upgrades.registry import InstanceUpgradeRegistry, default_upgrade_registry
from ua_kernel.ports.upgrades import UPGRADE_PHASE_ORDER, UpgradePhase, UpgradeStepContext

REPO_ROOT = Path(__file__).resolve().parents[1]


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
    """Every active upgrade step is registered in its exact production phase and order (C04, C25)."""
    registry = default_upgrade_registry()
    ordered_by_phase = {
        phase: tuple(step.step_id for step in registry.steps_for_phase(phase))
        for phase in UPGRADE_PHASE_ORDER
    }
    assert ordered_by_phase == {
        UpgradePhase.EARLY_PREFLIGHT: ("nats_auth_inspect", "protocol1_ids", "nats_auth_cleanup"),
        UpgradePhase.POST_ENV_PREFLIGHT: ("telemetry_credentials",),
        UpgradePhase.POST_AUTHORITY: ("authority_tokens", "gateway_work"),
        UpgradePhase.PRE_TEAM_START: ("adapter_host_files",),
    }

    # Every production module under instance_upgrades/ (except __init__, _ports, registry) is backed by >=1 step.
    upgrades_dir = REPO_ROOT / "instance_upgrades"
    step_modules = {
        p.stem
        for p in upgrades_dir.glob("*.py")
        if p.stem not in {"__init__", "_ports", "registry"}
    }
    registered_ids = {
        step_id for step_ids in ordered_by_phase.values() for step_id in step_ids
    }
    assert step_modules <= registered_ids

    for step_id in registered_ids:
        assert registry.step_by_id(step_id).step_id == step_id

    with pytest.raises(KeyError):
        registry.step_by_id("nonexistent_upgrade_step")


def test_launchers_use_registry_only_and_registry_never_imports_subprocess() -> None:
    """Launchers never import instance_upgrades submodules directly, and registry stays subprocess-free (A4, C25)."""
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


def test_fresh_install_post_authority_runs_in_process_and_pre_team_uses_cli_entrypoint(
    tmp_path: Path,
) -> None:
    """On a fresh 0.10 install, authority_tokens and gateway_work finish in-process; adapter_host_files uses cli_entrypoint."""
    from docker.launch_headless import build_adapter_host_files_task
    from runtime_settings.security import removed_signing_key_env_names

    signing_key_var = removed_signing_key_env_names()[0]
    config, config_path = _make_config(tmp_path)
    env_path = config.instance_root_path / "team.env"
    env_path.write_text(f"KEEP_ME=1\n{signing_key_var}=stale-old-key\n", encoding="utf-8")

    registry = default_upgrade_registry()
    inherited_env: dict[str, str] = {
        "TEAM_INSTANCE_ROOT": str(config.instance_root_path),
        signing_key_var: "stale-old-key",
    }
    child_calls: list[tuple[Sequence[str], Mapping[str, str]]] = []
    custom_cli = tmp_path / "custom" / "assistant_cli.py"

    ctx = UpgradeStepContext(
        config=config,
        config_path=config_path,
        env_path=env_path,
        inherited_env=inherited_env,
        gateway_env=dict(inherited_env),
        python_executable="/usr/bin/python-test",
        cli_entrypoint=custom_cli,
        run_child=lambda cmd, env: (child_calls.append((cmd, env)) or 0),
    )

    # POST_AUTHORITY on a fresh install completes both steps in-process without spawning children.
    auth_res = registry.step_by_id("authority_tokens").run(ctx)
    assert auth_res.phase is UpgradePhase.POST_AUTHORITY
    assert auth_res.status == "applied_in_process"
    assert auth_res.hook is None
    assert signing_key_var not in inherited_env
    assert signing_key_var not in env_path.read_text(encoding="utf-8")
    assert "KEEP_ME=1" in env_path.read_text(encoding="utf-8")

    gw_res = registry.step_by_id("gateway_work").run(ctx)
    assert gw_res.phase is UpgradePhase.POST_AUTHORITY
    assert gw_res.status == "applied_in_process"
    assert gw_res.hook is None
    assert child_calls == []

    # Second run is a no-op with status='done'.
    assert registry.step_by_id("authority_tokens").run(ctx).status == "done"
    assert registry.step_by_id("gateway_work").run(ctx).status == "done"

    # PRE_TEAM_START uses UpgradeStepContext.cli_entrypoint directly (no positional patching).
    adapter_step = registry.step_by_id("adapter_host_files")
    assert adapter_step.is_pending(ctx) is True
    adapter_res = adapter_step.run(ctx)
    assert adapter_res.phase is UpgradePhase.PRE_TEAM_START
    assert adapter_res.status == "child_process"
    assert adapter_res.child_command is not None
    assert adapter_res.child_command[:7] == (
        "/usr/bin/python-test",
        "-u",
        str(custom_cli),
        "upgrade",
        "adapter-host-files",
        "--config",
        str(config_path),
    )

    task = build_adapter_host_files_task(config, config_path, inherited_env, python_executable="/usr/bin/python-test")
    assert task is not None
    label, command, _env = task
    assert label == "upgrade step for adapter-host files"
    assert command[3:7] == ["upgrade", "adapter-host-files", "--config", str(config_path)]

    # Once the completion marker exists, adapter_host_files short-circuits.
    marker = config.layout.adapter_host_files_upgrade_path
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text("done\n", encoding="utf-8")
    assert adapter_step.is_pending(ctx) is False
    assert adapter_step.run(ctx).status == "done"
    assert build_adapter_host_files_task(config, config_path, inherited_env) is None


def test_legacy_09_fixture_authority_and_gateway_work_use_child_hooks_and_isolate_signing_keys(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """On a 0.9.x fixture with legacy rows/state, POST_AUTHORITY isolates legacy keys to the child and cleans team.env."""
    from docker.launch_headless import prepare_authority_tokens_for_launch, prepare_gateway_work_for_launch
    from runtime_settings.security import removed_signing_key_env_names

    signing_key_var = removed_signing_key_env_names()[0]
    config, config_path = _make_config(tmp_path)
    env_path = config.instance_root_path / "team.env"
    env_path.write_text(f"KEEP_ME=1\n{signing_key_var}=legacy-signing-secret\n", encoding="utf-8")

    # Seed existing instance state (trust/expected-hosts.json) so gateway_work runs its child upgrade.
    config.layout.trust_expected_hosts_path.parent.mkdir(parents=True, exist_ok=True)
    config.layout.trust_expected_hosts_path.write_text("{}\n", encoding="utf-8")

    # Force authority_tokens to observe legacy rows (as on a 0.9.x upgrade).
    monkeypatch.setattr("instance_upgrades.authority_tokens.has_legacy_authority_records", lambda *_a, **_kw: True)

    inherited_env: dict[str, str] = {
        "TEAM_INSTANCE_ROOT": str(config.instance_root_path),
        signing_key_var: "legacy-signing-secret",
    }
    captured_runs: list[tuple[list[str], dict[str, str]]] = []

    def _fake_subprocess_run(command: list[str], *, cwd: Path, env: dict[str, str], check: bool) -> SimpleNamespace:
        captured_runs.append((list(command), dict(env)))
        if "authority-tokens" in command:
            marker = config.layout.authority_tokens_upgrade_path
            marker.parent.mkdir(parents=True, exist_ok=True)
            marker.write_text(json.dumps({"team_id": str(config.manager.team_id)}), encoding="utf-8")
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr("docker.launch_headless.subprocess.run", _fake_subprocess_run)

    auth_hook = prepare_authority_tokens_for_launch(
        config,
        config_path,
        inherited_env,
        env_path=env_path,
        allow_unverifiable=True,
    )
    gw_hook = prepare_gateway_work_for_launch(config, config_path, inherited_env)

    # Legacy signing key is immediately stripped from inherited_env so runtime services never see it.
    assert signing_key_var not in inherited_env
    assert auth_hook is not None
    assert gw_hook is not None

    # Running the hooks invokes the real child commands with isolated legacy keys and cleans team.env.
    auth_hook()
    gw_hook()
    assert len(captured_runs) == 2
    auth_cmd, auth_env = captured_runs[0]
    gw_cmd, gw_env = captured_runs[1]
    assert auth_cmd[3:7] == ["upgrade", "authority-tokens", "--config", str(config_path)]
    assert "--allow-unverifiable" in auth_cmd
    assert auth_env[signing_key_var] == "legacy-signing-secret"
    assert signing_key_var not in env_path.read_text(encoding="utf-8")
    assert gw_cmd[3:7] == ["upgrade", "gateway-work", "--config", str(config_path)]
    assert signing_key_var not in gw_env


def test_early_preflight_protocol1_refusal_gates_nats_auth_cleanup_in_launch_headless(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When protocol1_ids refuses a 0.9 bundled fixture, launch_headless stops before cleaning team.env or config."""
    import docker.launch_headless as launch_headless

    instance_root = tmp_path / "legacy09"
    (instance_root / "control").mkdir(parents=True)
    env_path = instance_root / "team.env"
    original_env = "OPENAI_API_KEY=sk-keep\nNATS_USER=legacy-user\nNATS_PASSWORD=legacy-pass\n"
    env_path.write_text(original_env, encoding="utf-8")
    config_path = instance_root / "instance_config.yaml"
    original_yaml = (
        "schema_version: 12\n"
        "instance_name: legacy-over-cap\n"
        f"instance_root: {instance_root}\n"
        "gateway:\n"
        f"  team_id: {'team_' + 'x' * 25}\n"
        "timezone: UTC\n"
        "launch:\n"
        "  secrets_source: env_file\n"
        f"  env_file_path: {env_path}\n"
    )
    config_path.write_text(original_yaml, encoding="utf-8")

    for var in ("NATS_USER", "NATS_PASSWORD", "NATS_USER_FILE", "NATS_PASSWORD_FILE", "TEAM_LOCAL_NATS_ENABLED"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(sys, "argv", ["launch_headless.py", "--config", str(config_path)])
    assert launch_headless.main() == 2

    # Because protocol1_ids refused before nats_auth_cleanup ran, both files remain untouched for 0.9 rollback.
    assert env_path.read_text(encoding="utf-8") == original_env
    assert config_path.read_text(encoding="utf-8") == original_yaml


def test_instance_upgrade_registry_rejects_duplicate_step_ids() -> None:
    step = SimpleNamespace(
        step_id="dup",
        phase=UpgradePhase.EARLY_PREFLIGHT,
        is_pending=lambda _ctx: False,
        run=lambda _ctx: None,
    )
    with pytest.raises(ValueError, match="Duplicate upgrade step id"):
        InstanceUpgradeRegistry((step, step))  # type: ignore[arg-type]
