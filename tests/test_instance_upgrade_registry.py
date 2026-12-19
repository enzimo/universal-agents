"""Golden phase-order, single-path launcher, fresh-install, and 0.9.x upgrade tests for P30 (C04, C25, C28-C30)."""

from __future__ import annotations

import ast
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import SimpleNamespace

import pytest

import instance_upgrades.registry as upgrade_registry_mod
from instance_upgrades.registry import InstanceUpgradeRegistry, default_upgrade_registry
from ua_kernel.ports.upgrades import UPGRADE_PHASE_ORDER, UpgradePhase, UpgradeStepContext

REPO_ROOT = Path(__file__).resolve().parents[1]

# Pinned set of non-step public functions in instance_upgrades/registry.py (C29).
# Adding any new upgrade helper instead of a registered UpgradeStep fails this guard.
PINNED_REGISTRY_PUBLIC_FUNCTIONS: frozenset[str] = frozenset(
    {
        "default_upgrade_registry",
        "load_saved_config_for_protocol1_check",
        "precheck_bundle_early_nats_auth",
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
    """Every active upgrade step is registered in its exact production phase and order (C04, C25, C28-C29)."""
    registry = default_upgrade_registry()
    ordered_by_phase = {
        phase: tuple(step.step_id for step in registry.steps_for_phase(phase))
        for phase in UPGRADE_PHASE_ORDER
    }
    assert ordered_by_phase == {
        UpgradePhase.EARLY_PREFLIGHT: (
            "nats_auth_inspect",
            "protocol1_ids",
            "nats_auth_env_file_cleanup",
            "nats_auth_ambient_strip",
        ),
        UpgradePhase.PRE_ENV_PREFLIGHT: ("authority_signing_key_self_heal",),
        UpgradePhase.POST_ENV_PREFLIGHT: (
            "telemetry_credentials",
            "mcp_legacy_sse_cleanup",
        ),
        UpgradePhase.POST_AUTHORITY: ("authority_tokens", "gateway_work"),
        UpgradePhase.PRE_TEAM_START: ("adapter_host_files",),
    }

    # C32: Every production module under instance_upgrades/ (except __init__, _ports, registry)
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
    """Launchers never import instance_upgrades submodules directly, registry stays subprocess-free, and exports are pinned (A4, C25, C29)."""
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


def _extract_handled_step_ids_and_fail_closed_else(for_node: ast.For) -> tuple[list[str], bool]:
    """Extract step_id literals handled in an if/elif chain and whether the final else raises RuntimeError."""
    handled: list[str] = []
    # Find the top-level If statement inside the loop body.
    if_nodes = [stmt for stmt in for_node.body if isinstance(stmt, ast.If)]
    if len(if_nodes) != 1:
        return handled, False
    cur: ast.If | None = if_nodes[0]
    has_fail_closed_else = False
    while cur is not None:
        test = cur.test
        if (
            isinstance(test, ast.Compare)
            and isinstance(test.left, ast.Attribute)
            and test.left.attr == "step_id"
            and len(test.comparators) == 1
            and isinstance(test.comparators[0], ast.Constant)
            and isinstance(test.comparators[0].value, str)
        ):
            handled.append(test.comparators[0].value)
        if len(cur.orelse) == 1 and isinstance(cur.orelse[0], ast.If):
            cur = cur.orelse[0]
        else:
            has_fail_closed_else = (
                len(cur.orelse) == 1
                and isinstance(cur.orelse[0], ast.Raise)
                and isinstance(cur.orelse[0].exc, ast.Call)
                and isinstance(cur.orelse[0].exc.func, ast.Name)
                and cur.orelse[0].exc.func.id == "RuntimeError"
            )
            cur = None
    return handled, has_fail_closed_else


def test_launcher_phase_dispatch_loops_match_registry_and_fail_closed_on_unknown_step() -> None:
    """Every id-dispatching steps_for_phase loop in both launchers handles the exact registered ids and raises on else (C28)."""
    registry = default_upgrade_registry()
    for launcher_rel in ("docker/launch_headless.py", "docker/run_bundle.py"):
        tree = ast.parse((REPO_ROOT / launcher_rel).read_text(encoding="utf-8"), filename=launcher_rel)
        checked_phases: set[UpgradePhase] = set()
        for node in ast.walk(tree):
            if not isinstance(node, ast.For):
                continue
            call = node.iter
            if (
                isinstance(call, ast.Call)
                and isinstance(call.func, ast.Attribute)
                and call.func.attr == "steps_for_phase"
                and len(call.args) == 1
                and isinstance(call.args[0], ast.Attribute)
                and isinstance(call.args[0].value, ast.Name)
                and call.args[0].value.id == "UpgradePhase"
            ):
                phase = UpgradePhase[call.args[0].attr]
                if phase not in {UpgradePhase.EARLY_PREFLIGHT, UpgradePhase.PRE_ENV_PREFLIGHT}:
                    continue
                handled, fail_closed = _extract_handled_step_ids_and_fail_closed_else(node)
                expected = [step.step_id for step in registry.steps_for_phase(phase)]
                assert handled == expected, f"{launcher_rel} {phase} handles {handled}, expected {expected}"
                assert fail_closed, f"{launcher_rel} {phase} loop is missing fail-closed else: raise RuntimeError(...)"
                checked_phases.add(phase)
        assert checked_phases == {UpgradePhase.EARLY_PREFLIGHT, UpgradePhase.PRE_ENV_PREFLIGHT}

    # C31: Verify docker/run_bundle.py main() actually invokes the two EARLY_PREFLIGHT steps
    # that check_ids_then_upgrade_config explicitly skips via 'continue'.
    bundle_tree = ast.parse(
        (REPO_ROOT / "docker/run_bundle.py").read_text(encoding="utf-8"),
        filename="docker/run_bundle.py",
    )
    bundle_main = next(
        node for node in bundle_tree.body if isinstance(node, ast.FunctionDef) and node.name == "main"
    )
    main_step_by_id_calls: set[str] = set()
    for node in ast.walk(bundle_main):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "step_by_id"
            and len(node.args) == 1
            and isinstance(node.args[0], ast.Constant)
            and isinstance(node.args[0].value, str)
        ):
            main_step_by_id_calls.add(node.args[0].value)
    assert {"nats_auth_inspect", "nats_auth_ambient_strip"} <= main_step_by_id_calls


def test_unhandled_or_reordered_early_preflight_step_raises_in_both_launchers(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Registering an unknown EARLY_PREFLIGHT step or reordering protocol1_ids before inspect fails loudly (C28)."""
    import docker.launch_headless as launch_headless
    import docker.run_bundle as run_bundle

    config, config_path = _make_config(tmp_path)
    unknown_step = SimpleNamespace(
        step_id="future_unknown_step",
        phase=UpgradePhase.EARLY_PREFLIGHT,
        source_module="future_unknown_step",
        is_pending=lambda _ctx: False,
        run=lambda _ctx: None,
    )
    reg_with_unknown = InstanceUpgradeRegistry(
        (*upgrade_registry_mod._ORDERED_STEPS, unknown_step)  # type: ignore[arg-type]
    )

    monkeypatch.setattr(upgrade_registry_mod, "default_upgrade_registry", lambda: reg_with_unknown)
    monkeypatch.setattr(run_bundle, "default_upgrade_registry", lambda: reg_with_unknown)
    with pytest.raises(RuntimeError, match="Unhandled EARLY_PREFLIGHT upgrade step 'future_unknown_step'"):
        run_bundle.check_ids_then_upgrade_config(config, {})

    monkeypatch.setattr(sys, "argv", ["launch_headless.py", "--config", str(config_path)])
    with pytest.raises(RuntimeError, match="Unhandled EARLY_PREFLIGHT upgrade step 'future_unknown_step'"):
        launch_headless.main()

    # Reordering protocol1_ids before nats_auth_inspect fails loudly instead of passing False silently.
    reordered = InstanceUpgradeRegistry(
        (
            upgrade_registry_mod.Protocol1IdsUpgradeStep(),
            upgrade_registry_mod.NatsAuthInspectUpgradeStep(),
            upgrade_registry_mod.NatsAuthEnvFileCleanupUpgradeStep(),
            upgrade_registry_mod.NatsAuthAmbientStripUpgradeStep(),
            upgrade_registry_mod.AuthoritySigningKeySelfHealUpgradeStep(),
            upgrade_registry_mod.TelemetryCredentialsUpgradeStep(),
            upgrade_registry_mod.AuthorityTokensUpgradeStep(),
            upgrade_registry_mod.GatewayWorkUpgradeStep(),
            upgrade_registry_mod.AdapterHostFilesUpgradeStep(),
        )
    )
    monkeypatch.setattr(upgrade_registry_mod, "default_upgrade_registry", lambda: reordered)
    with pytest.raises(RuntimeError, match="requires 'nats_auth_inspect' to run first"):
        launch_headless.main()


def test_pre_env_preflight_signing_key_self_heal_step(tmp_path: Path) -> None:
    """PRE_ENV_PREFLIGHT authority_signing_key_self_heal cleans retired keys only once upgrade is complete (C29)."""
    from runtime_settings.security import removed_signing_key_env_names

    signing_key_var = removed_signing_key_env_names()[0]
    config, config_path = _make_config(tmp_path)
    env_path = config.instance_root_path / "team.env"
    env_path.write_text(f"KEEP_ME=1\n{signing_key_var}=old-secret\n", encoding="utf-8")
    ambient = {signing_key_var: "old-secret", "OTHER": "keep"}

    step = default_upgrade_registry().step_by_id("authority_signing_key_self_heal")
    ctx = UpgradeStepContext(
        config=config,
        config_path=config_path,
        env_path=env_path,
        inherited_env=ambient,
    )

    # Before marker exists: skipped, data=False, files/env untouched.
    before = step.run(ctx)
    assert before.phase is UpgradePhase.PRE_ENV_PREFLIGHT
    assert before.status == "skipped"
    assert before.data is False
    assert signing_key_var in ambient
    assert signing_key_var in env_path.read_text(encoding="utf-8")

    # Once authority-tokens upgrade marker exists: applied, data=True, cleans team.env and ambient env.
    marker = config.layout.authority_tokens_upgrade_path
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text(json.dumps({"team_id": str(config.manager.team_id)}), encoding="utf-8")

    after = step.run(ctx)
    assert after.status == "applied"
    assert after.data is True
    assert signing_key_var not in ambient
    assert ambient["OTHER"] == "keep"
    assert signing_key_var not in env_path.read_text(encoding="utf-8")
    assert "KEEP_ME=1" in env_path.read_text(encoding="utf-8")


def test_fresh_install_post_authority_runs_in_process_and_pre_team_uses_cli_entrypoint(
    tmp_path: Path,
) -> None:
    """On a fresh 0.10 install, authority_tokens and gateway_work finish in-process; adapter_host_files uses cli_entrypoint."""
    from docker.launch_headless import build_first_start_tasks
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

    tasks = build_first_start_tasks(config, config_path, broker_env={}, gateway_env=inherited_env)
    assert len(tasks) == 1
    label, command, _env = tasks[0]
    assert label == "upgrade step for adapter-host files"
    assert command[3:7] == ["upgrade", "adapter-host-files", "--config", str(config_path)]

    # Once the completion marker exists, adapter_host_files short-circuits.
    marker = config.layout.adapter_host_files_upgrade_path
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text("done\n", encoding="utf-8")
    assert adapter_step.is_pending(ctx) is False
    assert adapter_step.run(ctx).status == "done"
    assert build_first_start_tasks(config, config_path, broker_env={}, gateway_env=inherited_env) == ()


def test_legacy_09_fixture_authority_and_gateway_work_use_child_hooks_and_isolate_signing_keys(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """On a 0.9.x fixture, POST_AUTHORITY keeps child_env/child_command None, isolates legacy keys to the hook, and cleans team.env (C25, C30)."""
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

    def _fake_run_child(command: Sequence[str], env: Mapping[str, str]) -> int:
        cmd_list = list(command)
        captured_runs.append((cmd_list, dict(env)))
        if "authority-tokens" in cmd_list:
            marker = config.layout.authority_tokens_upgrade_path
            marker.parent.mkdir(parents=True, exist_ok=True)
            marker.write_text(json.dumps({"team_id": str(config.manager.team_id)}), encoding="utf-8")
        return 0

    ctx = UpgradeStepContext(
        config=config,
        config_path=config_path,
        env_path=env_path,
        inherited_env=inherited_env,
        allow_unverifiable=True,
        run_child=_fake_run_child,
    )
    registry = default_upgrade_registry()
    auth_res = registry.step_by_id("authority_tokens").run(ctx)
    gw_res = registry.step_by_id("gateway_work").run(ctx)

    # C30: POST_AUTHORITY results never expose retired signing secrets in child_env or child_command.
    assert auth_res.status == "child_process"
    assert auth_res.child_env is None
    assert auth_res.child_command is None
    assert auth_res.hook is not None

    assert gw_res.status == "child_process"
    assert gw_res.child_env is None
    assert gw_res.child_command is None
    assert gw_res.hook is not None

    # Legacy signing key is immediately stripped from inherited_env so runtime services never see it.
    assert signing_key_var not in inherited_env

    # Running the hooks invokes the real child commands with isolated legacy keys and cleans team.env.
    auth_res.hook()
    gw_res.hook()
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

    # Because protocol1_ids refused before nats_auth_env_file_cleanup ran, both files remain untouched for 0.9 rollback.
    assert env_path.read_text(encoding="utf-8") == original_env
    assert config_path.read_text(encoding="utf-8") == original_yaml


def test_run_bundle_refuses_unfinished_import_even_with_passed_protocol1_record(
    tmp_path: Path,
) -> None:
    """C34: run_bundle.check_ids_then_upgrade_config refuses an unfinished import before check_due, leaving team.env and config untouched."""
    import docker.run_bundle as run_bundle

    config, config_path = _make_config(tmp_path)
    # Write a passed protocol1_ids record (simulating a prior 0.10 start) AND an unfinished team import marker.
    passed_record = config.layout.protocol1_ids_check_path
    passed_record.parent.mkdir(parents=True, exist_ok=True)
    passed_record.write_text(json.dumps({"team_id": str(config.manager.team_id)}), encoding="utf-8")

    import_marker = config.layout.team_import_marker_path
    import_marker.parent.mkdir(parents=True, exist_ok=True)
    import_marker.write_text("{}\n", encoding="utf-8")

    env_path = config.instance_root_path / "team.env"
    original_env = "OPENAI_API_KEY=sk-keep\nNATS_USER=legacy-user\nNATS_PASSWORD=legacy-pass\n"
    env_path.write_text(original_env, encoding="utf-8")
    original_config = config_path.read_text(encoding="utf-8")

    refusal = run_bundle.check_ids_then_upgrade_config(
        config,
        {},
        env_path=env_path,
        allow_bundled_nats_auth_cleanup=True,
    )
    assert refusal is not None and refusal.startswith("event=team_import_unfinished")
    assert env_path.read_text(encoding="utf-8") == original_env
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
