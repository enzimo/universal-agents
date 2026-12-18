"""Tests for fail-closed PortSlot mechanics, startup wiring completeness, repeat-call idempotency, and CP1b/CP1c ports (C01, C07, C08, C10, C13-C17)."""

from __future__ import annotations

import subprocess
import sys
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Protocol

import pytest

from runtime_wiring import (
    assert_ports_wired,
    missing_ports_for,
    wire_ports,
)
from ua_kernel.port_slot import PortSlot
from ua_kernel.ports.errors import ProcessKind, UnwiredPortError

REPO_ROOT = Path(__file__).resolve().parents[1]


class _SamplePort(Protocol):
    def ping(self) -> str: ...


class _ImplA:
    def ping(self) -> str:
        return "a"


class _ImplB:
    def ping(self) -> str:
        return "b"


def test_port_slot_fails_closed_and_has_no_optional_fallback() -> None:
    assert not hasattr(PortSlot, "get_optional"), "get_optional() must stay deleted (C10 / A2)"

    with pytest.raises(ValueError, match="at least one ProcessKind"):
        PortSlot("sample.empty", required_for=frozenset())

    slot: PortSlot[_SamplePort] = PortSlot("sample.port", required_for=frozenset({ProcessKind.AGENT}))
    assert not slot.is_bound()

    with pytest.raises(UnwiredPortError) as exc_info:
        slot.require()
    assert isinstance(exc_info.value, RuntimeError)
    assert exc_info.value.port_name == "sample.port"
    assert "sample.port" in str(exc_info.value)


def test_port_slot_bind_is_idempotent_for_same_object_and_rejects_different_object() -> None:
    slot: PortSlot[_SamplePort] = PortSlot("sample.rebind", required_for=frozenset({ProcessKind.AGENT}))
    impl_a = _ImplA()
    impl_b = _ImplB()

    slot.bind(impl_a)
    slot.bind(impl_a)  # Idempotent for the exact same instance.
    assert slot.require() is impl_a

    with pytest.raises(RuntimeError, match="already bound to a different implementation"):
        slot.bind(impl_b)
    assert slot.require() is impl_a

    with slot.override(impl_b):
        assert slot.require() is impl_b
    assert slot.require() is impl_a

    with pytest.raises(ValueError, match="boom"):
        with slot.override(None):
            assert not slot.is_bound()
            raise ValueError("boom")
    assert slot.require() is impl_a

    errors: list[BaseException] = []

    def _worker() -> None:
        try:
            for _ in range(200):
                slot.bind(impl_a)
                assert slot.require().ping() == "a"
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=_worker) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors


def test_assert_ports_wired_fails_closed_when_required_slot_unbound(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import runtime_wiring.bootstrap as bootstrap

    unbound_slot: PortSlot[_SamplePort] = PortSlot(
        "test.required.agent",
        required_for=frozenset({ProcessKind.AGENT}),
    )
    other_slot: PortSlot[_SamplePort] = PortSlot(
        "test.required.broker",
        required_for=frozenset({ProcessKind.BROKER}),
    )
    monkeypatch.setattr(bootstrap, "ALL_PORT_SLOTS", (unbound_slot, other_slot))

    assert missing_ports_for(ProcessKind.AGENT) == ("test.required.agent",)
    assert missing_ports_for(ProcessKind.GATEWAY) == ()

    with pytest.raises(UnwiredPortError, match="test.required.agent"):
        assert_ports_wired(ProcessKind.AGENT)

    unbound_slot.bind(_ImplA())
    assert_ports_wired(ProcessKind.AGENT)
    with pytest.raises(UnwiredPortError, match="test.required.broker"):
        assert_ports_wired(ProcessKind.BROKER)


def test_clear_all_port_slots_fixture_fails_closed_on_lower_stack_ports(
    clear_all_port_slots: None,
    tmp_path: Path,
) -> None:
    """Cleared lower-stack slots fail closed with UnwiredPortError rather than silently falling back (C01, C10)."""
    from runtime_settings.agents import _tool_function_names, check_tool_names
    from runtime_settings.approval_cutover import old_approval_records
    from runtime_settings.instance_config import (
        GatewayInstanceConfig,
        resolve_team_composition_startup_agents,
    )
    from storage._ports import AUTHORITY_VERIFIER_PORT

    _tool_function_names.cache_clear()
    with pytest.raises(UnwiredPortError, match="runtime_settings.access_catalog"):
        check_tool_names("allowed_tools", ["read_file"])

    with pytest.raises(UnwiredPortError, match="runtime_settings.mcp_record_paths"):
        old_approval_records(tmp_path)

    with pytest.raises(UnwiredPortError, match="storage.authority_verifier"):
        AUTHORITY_VERIFIER_PORT.require()

    # resolve_team_composition_startup_agents resolves TEAM_COMPOSITION_PORT OUTSIDE its broad
    # except block so an unwired port fails closed instead of silently returning base agents (C01).
    dummy_cfg = GatewayInstanceConfig.model_construct(
        gateway=GatewayInstanceConfig.model_fields["gateway"].default_factory(),  # type: ignore[misc]
    )
    with pytest.raises(UnwiredPortError, match="runtime_settings.team_composition"):
        resolve_team_composition_startup_agents(dummy_cfg)

    # CP1c consumer slots also fail closed when cleared.
    from access_catalog._ports import MCP_ACTIVE_CONNECTIONS_PORT
    from access_control._ports import MCP_RECORD_VALIDATION_PORT
    from custom_agents._ports import MODEL_RUNTIME_REFRESH_PORT
    from installation_authority._ports import INSTANCE_AGENT_CATALOG_PORT
    from runtime_hosting._ports import BROKER_CREDENTIAL_RESOLUTION_PORT
    from secure_tool_broker._ports import CODE_SANDBOX_PORT, TEAM_TRANSFER_BROKER_PORT
    from secure_tools._ports import INSTALLED_CLI_RUNNER_PORT

    for slot, expected_name in (
        (MCP_ACTIVE_CONNECTIONS_PORT, "access_catalog.mcp_active_connections"),
        (MCP_RECORD_VALIDATION_PORT, "access_control.mcp_record_validation"),
        (MODEL_RUNTIME_REFRESH_PORT, "custom_agents.model_runtime_refresh"),
        (INSTANCE_AGENT_CATALOG_PORT, "installation_authority.instance_agent_catalog"),
        (BROKER_CREDENTIAL_RESOLUTION_PORT, "runtime_hosting.broker_credential_resolution"),
        (INSTALLED_CLI_RUNNER_PORT, "secure_tools.installed_cli_runner"),
        (CODE_SANDBOX_PORT, "secure_tool_broker.code_sandbox"),
        (TEAM_TRANSFER_BROKER_PORT, "secure_tool_broker.team_transfer_broker"),
    ):
        with pytest.raises(UnwiredPortError, match=expected_name):
            slot.require()

    # Re-wiring satisfies every ProcessKind cleanly.
    for kind in ProcessKind:
        wire_ports(kind)
        assert_ports_wired(kind)
    _tool_function_names.cache_clear()


@pytest.mark.parametrize(
    ("entry_module", "prepare_fn", "kind"),
    (
        ("strands_main", "_prepare_agent_process", ProcessKind.AGENT),
        ("assistant_cli", "_prepare_gateway_process", ProcessKind.GATEWAY),
        ("assistant_cli", "_prepare_adapter_host_process", ProcessKind.ADAPTER_HOST),
        ("assistant_cli", "_prepare_broker_process", ProcessKind.BROKER),
        ("assistant_cli", "_prepare_team_services_process", ProcessKind.TEAM_SERVICES),
        ("assistant_cli", "_prepare_authority_process", ProcessKind.AUTHORITY),
        ("assistant_cli", "_prepare_execution_controller_process", ProcessKind.EXECUTION_CONTROLLER),
        ("assistant_cli", "_prepare_upgrade_child_process", ProcessKind.UPGRADE_CHILD),
        ("assistant_cli", "_prepare_team_transfer_process", ProcessKind.TEAM_TRANSFER),
        ("assistant_cli", "_prepare_cli_process", ProcessKind.CLI),
        ("docker.launch_headless", "_prepare_launcher_process", ProcessKind.LAUNCHER),
        ("docker.run_bundle", "_prepare_bundle_launcher_process", ProcessKind.LAUNCHER),
        ("mcp.skills_mcp", "_prepare_skills_mcp_process", ProcessKind.MCP_SERVER),
        ("scripts.validate_agent_catalog", "_prepare_operator_script_process", ProcessKind.OPERATOR_SCRIPT),
        ("scripts.upgrade_local_schedules", "_prepare_operator_script_process", ProcessKind.OPERATOR_SCRIPT),
        ("scripts.retire_runtime_snapshots", "_prepare_operator_script_process", ProcessKind.OPERATOR_SCRIPT),
    ),
)
def test_real_entry_point_prepare_wires_ports_in_fresh_interpreter_without_conftest(
    entry_module: str,
    prepare_fn: str,
    kind: ProcessKind,
) -> None:
    """Every real entry point's startup helper wires its ProcessKind cleanly (and idempotently on repeat) without conftest (C01, C08, C13)."""
    probe = f"""
import importlib
import importlib.util
import sys
from pathlib import Path
from ua_kernel.ports.errors import ProcessKind
from runtime_wiring import assert_ports_wired

entry_module = {entry_module!r}
if entry_module == "mcp.skills_mcp":
    # mcp/ has no __init__.py (the third-party mcp SDK owns the top-level package);
    # skills_mcp.py is executed directly as a script path.
    spec = importlib.util.spec_from_file_location("skills_mcp_script", Path("mcp/skills_mcp.py").resolve())
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
else:
    mod = importlib.import_module(entry_module)
prepare = getattr(mod, {prepare_fn!r})
prepare()
prepare()  # Repeat call must remain idempotent under strict PortSlot.bind() (C13).
assert_ports_wired(ProcessKind({kind.value!r}))
assert "tests.conftest" not in sys.modules
"""
    completed = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr or completed.stdout


@pytest.mark.parametrize(
    ("second_prepare_fn", "second_kind"),
    (
        ("_prepare_gateway_process", ProcessKind.GATEWAY),
        ("_prepare_broker_process", ProcessKind.BROKER),
        ("_prepare_team_services_process", ProcessKind.TEAM_SERVICES),
        ("_prepare_authority_process", ProcessKind.AUTHORITY),
        ("_prepare_execution_controller_process", ProcessKind.EXECUTION_CONTROLLER),
        ("_prepare_adapter_host_process", ProcessKind.ADAPTER_HOST),
        ("_prepare_upgrade_child_process", ProcessKind.UPGRADE_CHILD),
        ("_prepare_team_transfer_process", ProcessKind.TEAM_TRANSFER),
    ),
)
def test_sequential_cli_then_service_wiring_is_idempotent_under_strict_bind(
    second_prepare_fn: str,
    second_kind: ProcessKind,
) -> None:
    """Calling CLI wiring followed by any service/child wiring passes identical singletons (C13)."""
    probe = f"""
import assistant_cli
from ua_kernel.ports.errors import ProcessKind
from runtime_wiring import assert_ports_wired

assistant_cli._prepare_cli_process()
getattr(assistant_cli, {second_prepare_fn!r})()
assert_ports_wired(ProcessKind({second_kind.value!r}))
"""
    completed = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr or completed.stdout


def test_operator_scripts_run_on_instance_config_in_fresh_interpreter_without_conftest(
    tmp_path: Path,
) -> None:
    """Documented operator scripts load instance_config.yaml without UnwiredPortError in a fresh interpreter (C16)."""
    from runtime_settings.instance_config import GatewayInstanceConfig

    instance_root = tmp_path / "instance"
    instance_root.mkdir()
    config = GatewayInstanceConfig.create(
        instance_name="test-instance",
        instance_root=str(instance_root),
        team_id="test_team",
        timezone="UTC",
    )
    config_path = instance_root / "instance_config.yaml"
    config.save(config_path)

    # 1. validate_agent_catalog succeeds end-to-end on a fresh instance_config.yaml.
    validate_res = subprocess.run(
        [sys.executable, "scripts/validate_agent_catalog.py", "--config", str(config_path)],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert "UnwiredPortError" not in (validate_res.stderr + validate_res.stdout)
    assert validate_res.returncode == 0, validate_res.stderr or validate_res.stdout

    # 2. upgrade_local_schedules --dry-run loads instance_config.yaml without UnwiredPortError
    #    (it stops later on missing task_history.db, which proves config loading + port wiring ran).
    upgrade_res = subprocess.run(
        [
            sys.executable,
            "-m",
            "scripts.upgrade_local_schedules",
            "--config",
            str(config_path),
            "--team-id",
            "test_team",
            "--dry-run",
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    combined_upgrade = upgrade_res.stderr + upgrade_res.stdout
    assert "UnwiredPortError" not in combined_upgrade, combined_upgrade

    # 3. retire_runtime_snapshots --dry-run loads instance_config.yaml without UnwiredPortError.
    retire_res = subprocess.run(
        [
            sys.executable,
            "scripts/retire_runtime_snapshots.py",
            "--config",
            str(config_path),
            "--team-id",
            "test_team",
            "--dry-run",
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    combined_retire = retire_res.stderr + retire_res.stdout
    assert "UnwiredPortError" not in combined_retire, combined_retire


def test_default_values_reuse_ua_kernel_storage_and_schedule_constants() -> None:
    """STORAGE_DEFAULTS and AGENT_DEFAULTS stay identical to ua_kernel single-source constants (C17)."""
    from default_values import AGENT_DEFAULTS, STORAGE_DEFAULTS
    from ua_kernel.schedule_worker_defaults import (
        DEFAULT_MAX_LAUNCHES_PER_TYPE_PER_HOUR,
        DEFAULT_MAX_TOTAL_WORKERS_PER_TEAM,
        DEFAULT_MAX_WORKERS_PER_TYPE,
        DEFAULT_SCHEDULE_WORKER_LEASE_SECONDS,
    )
    from ua_kernel.storage_backends import (
        DEFAULT_SQLITE_STORAGE_PATH,
        DEFAULT_SQLITE_VECTOR_ENABLED,
        DEFAULT_SQLITE_VECTOR_PROVIDER,
        DEFAULT_SQLITE_VECTOR_REQUIRE_EXTENSION,
    )

    assert STORAGE_DEFAULTS.task_history_db_path.value == DEFAULT_SQLITE_STORAGE_PATH
    assert STORAGE_DEFAULTS.sqlite_vector_enabled.value is DEFAULT_SQLITE_VECTOR_ENABLED
    assert STORAGE_DEFAULTS.sqlite_vector_provider.value == DEFAULT_SQLITE_VECTOR_PROVIDER
    assert STORAGE_DEFAULTS.sqlite_vector_require_extension.value is DEFAULT_SQLITE_VECTOR_REQUIRE_EXTENSION
    assert AGENT_DEFAULTS.schedule_workers.value["lease_seconds"] == DEFAULT_SCHEDULE_WORKER_LEASE_SECONDS
    assert AGENT_DEFAULTS.worker_pools.value["default_max_workers_per_type"] == DEFAULT_MAX_WORKERS_PER_TYPE
    assert AGENT_DEFAULTS.worker_pools.value["max_total_workers_per_team"] == DEFAULT_MAX_TOTAL_WORKERS_PER_TEAM
    assert AGENT_DEFAULTS.worker_pools.value["max_launches_per_type_per_hour"] == DEFAULT_MAX_LAUNCHES_PER_TYPE_PER_HOUR


def test_script_reachability_guard_catches_transitive_helper_script_slot_leak(
    tmp_path: Path,
) -> None:
    """Allowlisted script -> helper script -> PortSlot module leak is detected (C20)."""
    from tests.test_runtime_architecture_boundaries import (
        _find_allowlisted_main_slot_leaks,
        _graph_with_scripts,
    )

    allowlisted_script = tmp_path / "export_example.py"
    allowlisted_script.write_text(
        "from scripts.helper_mod import load_helper\n",
        encoding="utf-8",
    )
    helper_script = tmp_path / "helper_mod.py"
    helper_script.write_text(
        "from runtime_settings.instance_config import GatewayInstanceConfig\n",
        encoding="utf-8",
    )
    fake_prod = tmp_path / "instance_config.py"
    fake_prod.write_text("", encoding="utf-8")

    graph = _graph_with_scripts(
        modules={
            "runtime_settings.instance_config": fake_prod,
            "runtime_settings._ports": fake_prod,
        },
        script_modules={
            "scripts.export_example": allowlisted_script,
            "scripts.helper_mod": helper_script,
        },
        runtime_graph={
            "runtime_settings.instance_config": {"runtime_settings._ports"},
            "runtime_settings._ports": set(),
        },
    )
    assert "scripts.helper_mod" in graph["scripts.export_example"]
    leaks = _find_allowlisted_main_slot_leaks(
        graph,
        ("scripts.export_example",),
        {"runtime_settings._ports"},
    )
    assert leaks == [
        "scripts.export_example transitively reaches PortSlot module(s): ['runtime_settings._ports']"
    ]


def test_strict_port_mypy_target_list_covers_every_port_slot_and_wiring_module() -> None:
    """scripts/check_port_types.py covers every ua_kernel/ports, */_ports.py, and runtime_wiring file (C22)."""
    from scripts.check_port_types import STRICT_PORT_MYPY_TARGETS

    targets = set(STRICT_PORT_MYPY_TARGETS)
    assert "ua_kernel/ports" in targets
    assert "runtime_wiring" in targets
    assert "access_control/proposals.py" in targets
    assert "access_control/call_arg_rules" in targets

    # Every consumer _ports.py module in the repo must be listed in STRICT_PORT_MYPY_TARGETS.
    for path in sorted(REPO_ROOT.rglob("_ports.py")):
        if any(part in {".git", ".venv", "__pycache__", "target", "node_modules", "tests"} for part in path.parts):
            continue
        rel = path.relative_to(REPO_ROOT).as_posix()
        assert rel in targets, f"{rel} missing from scripts.check_port_types.STRICT_PORT_MYPY_TARGETS"


def test_cp3a_agent_tool_ports_round_trip_and_fail_closed_when_unwired(
    clear_all_port_slots: None,
) -> None:
    """P01a/b and P02a PortSlots fail closed when unwired and preserve ContextVar semantics when wired."""
    from custom_agents._ports import (
        TOOL_CALL_SCOPE_PORT,
        TURN_CONTEXT_PORT,
        WORKSPACE_SCOPE_PORT,
    )
    from runtime_wiring import wire_agent_ports
    from ua_kernel.ports.turn_context import ActiveToolCall

    # Unwired slots fail closed with UnwiredPortError.
    for slot in (TURN_CONTEXT_PORT, TOOL_CALL_SCOPE_PORT, WORKSPACE_SCOPE_PORT):
        with pytest.raises(UnwiredPortError):
            slot.require()

    wire_agent_ports()

    # Wired TurnContextPort delegates to custom_tools.runtime_context ContextVars.
    with TURN_CONTEXT_PORT.require().task_work("task_cp3a") as work:
        assert work.task_id == "task_cp3a"
        assert TURN_CONTEXT_PORT.require().bound_task_id() == "task_cp3a"
        assert TURN_CONTEXT_PORT.require().current_task_work() is work

    assert TURN_CONTEXT_PORT.require().bound_task_id() is None

    # Wired ToolCallScopePort delegates active tool call + tool script ContextVars + runner path.
    call = ActiveToolCall(task_id="t1", identity_key=None, operation_id="op1", call_key="k1")
    TOOL_CALL_SCOPE_PORT.require().begin_active_tool_call(call)
    try:
        assert TOOL_CALL_SCOPE_PORT.require().active_tool_call() == call
    finally:
        TOOL_CALL_SCOPE_PORT.require().end_active_tool_call("k1")
    assert TOOL_CALL_SCOPE_PORT.require().active_tool_call() is None

    assert TOOL_CALL_SCOPE_PORT.require().in_tool_script() is False
    with TOOL_CALL_SCOPE_PORT.require().tool_script_call("tu_parent"):
        assert TOOL_CALL_SCOPE_PORT.require().in_tool_script() is True
        assert TOOL_CALL_SCOPE_PORT.require().script_parent_tool_use_id() == "tu_parent"
    assert TOOL_CALL_SCOPE_PORT.require().in_tool_script() is False
    assert TOOL_CALL_SCOPE_PORT.require().tool_script_runner_path().name == "tool_script_runner.py"


def test_cp3bc_tool_stop_folder_sandbox_and_catalog_ports_fail_closed_and_round_trip(
    clear_all_port_slots: None,
) -> None:
    """CP3bc PortSlots fail closed when unwired and wire tool_stop, folder/sandbox, catalog, and relocated hooks."""
    from custom_agents._ports import (
        FOLDER_POLICY_PORT,
        KNOWLEDGE_TOOL_PROVIDER_PORT,
        SANDBOX_WORKSPACE_IO_PORT,
        TOOL_CATALOG_PORT,
        TOOL_STOP_PORT,
    )
    from custom_tools._ports import AGENT_CATALOG_LOOKUP_PORT, AGENT_TYPE_SOURCE_PORT
    from custom_tools.agent_catalog_port import lookup_agent_type
    from custom_tools.agent_team_port import current_agent_type_map
    from runtime_wiring import wire_agent_ports

    for slot in (
        TOOL_STOP_PORT,
        FOLDER_POLICY_PORT,
        SANDBOX_WORKSPACE_IO_PORT,
        TOOL_CATALOG_PORT,
        KNOWLEDGE_TOOL_PROVIDER_PORT,
        AGENT_CATALOG_LOOKUP_PORT,
        AGENT_TYPE_SOURCE_PORT,
    ):
        with pytest.raises(UnwiredPortError):
            slot.require()

    # C39: Before wiring, both relocated catalog/team lookups fail closed with UnwiredPortError.
    with pytest.raises(UnwiredPortError):
        lookup_agent_type((), agent_type="__nonexistent_agent_type_cp3bc__")
    with pytest.raises(UnwiredPortError):
        current_agent_type_map()

    wire_agent_ports()

    stop = TOOL_STOP_PORT.require().create_tool_stop("agent_cp3bc", "task_cp3bc")
    assert stop.agent_id == "agent_cp3bc"
    assert stop.task_id == "task_cp3bc"
    assert stop.is_requested() is False
    assert stop.request("test_stop") is True
    assert stop.is_requested() is True
    assert stop.reason == "test_stop"

    # C38: Non-ToolStop handles raise TypeError on ToolStopPort process-control methods instead of AttributeError.
    with pytest.raises(TypeError, match="Expected custom_tools.tool_stop.ToolStop"):
        TOOL_STOP_PORT.require().live_process_groups(SimpleNamespace())  # type: ignore[arg-type]

    assert FOLDER_POLICY_PORT.require().is_same_or_child(Path("/a/b"), Path("/a")) is True
    assert FOLDER_POLICY_PORT.require().is_same_or_child(Path("/c/b"), Path("/a")) is False
    assert len(TOOL_CATALOG_PORT.require().all_provider_tools()) > 0
    assert KNOWLEDGE_TOOL_PROVIDER_PORT.require().knowledge_write_tool_name() == "knowledge_write"

    # C39: Relocated AGENT_CATALOG_LOOKUP_PORT and AGENT_TYPE_SOURCE_PORT work after wire_agent_ports().
    assert isinstance(current_agent_type_map(), dict)
    assert lookup_agent_type((), agent_type="__nonexistent_agent_type_cp3bc__") is None


def test_cp4_gateway_attachment_and_team_import_cleanup_ports_fail_closed_and_round_trip(
    clear_all_port_slots: None,
    tmp_path: Path,
) -> None:
    """CP4 PortSlots fail closed when unwired and round-trip against gateway attachments and team_transfer."""
    from custom_agents._ports import (
        GATEWAY_ATTACHMENT_READER_PORT,
        TEAM_IMPORT_REVIEW_CLEANUP_PORT,
    )
    from custom_messages.contracts.delivery_v1 import UserNotificationAttachment
    from runtime_wiring import wire_agent_ports
    from ua_kernel.instance_layout import InstanceLayout

    for slot in (GATEWAY_ATTACHMENT_READER_PORT, TEAM_IMPORT_REVIEW_CLEANUP_PORT):
        with pytest.raises(UnwiredPortError):
            slot.require()

    wire_agent_ports()

    # TeamImportReviewCleanupPort round-trips against a fresh layout with zero review folders.
    layout = InstanceLayout.at(tmp_path / "instance")
    layout.workspaces_dir.mkdir(parents=True, exist_ok=True)
    prune_result = TEAM_IMPORT_REVIEW_CLEANUP_PORT.require().prune_finished_team_import_reviews(layout)
    assert prune_result.reviews_removed == 0
    assert prune_result.files_removed == 0
    assert prune_result.bytes_removed == 0
    assert "removed 0 finished team-import review folders" in prune_result.instruction_sentence()

    # GatewayAttachmentReaderPort reads a real workspace file safely and refuses paths outside workspaces.
    team_dir = layout.workspaces_dir / "team"
    team_dir.mkdir(parents=True, exist_ok=True)
    report = team_dir / "summary.txt"
    report.write_bytes(b"hello cp4")
    fake_config = SimpleNamespace(
        workspace_path=layout.workspaces_dir,
        instance_root_path=layout.root,
        manager_storage_settings=None,
        manager=SimpleNamespace(team_id="test_team"),
        broker_credentials_path=None,
    )
    data, filename, content_type, kind = GATEWAY_ATTACHMENT_READER_PORT.require().read_outgoing_attachment_bytes(
        UserNotificationAttachment(path=str(report)),
        config=fake_config,
        person_id=None,
    )
    assert data == b"hello cp4"
    assert filename == "summary.txt"
    assert content_type == "text/plain"
    assert kind == "document"

    outside = tmp_path / "secret.txt"
    outside.write_bytes(b"do not read")
    with pytest.raises(ValueError):
        GATEWAY_ATTACHMENT_READER_PORT.require().read_outgoing_attachment_bytes(
            UserNotificationAttachment(path=str(outside)),
            config=fake_config,
            person_id=None,
        )


def test_cp5_protocol1_hooks_and_custom_tools_ports_fail_closed_and_dispatch_before_attach_agent(
    clear_all_port_slots: None,
) -> None:
    """CP5 / A2 / C07: Relocated Protocol 1 hooks, custom_tools DP7s slots, and gateway external_skills slot fail closed when unwired and work immediately after wire_agent_ports() before attach_agent()."""
    from assistant_gateway._ports import EXTERNAL_SKILLS_SYNC_PORT
    from custom_agents import protocol1_control_work, protocol1_work
    from custom_agents._ports import (
        PROTOCOL1_ACCESS_DECISION_PORT,
        PROTOCOL1_RECOVERY_HOOKS_PORT,
        PROTOCOL1_TASK_STEERING_PORT,
        PROTOCOL1_TASK_STOP_PORT,
        PROTOCOL1_TOOL_SETUP_EXPIRY_PORT,
        PROTOCOL1_WORK_HOOKS_PORT,
    )
    from custom_tools._ports import (
        RECORD_BUSY_ENRICHMENT_PORT,
        TOOLS_TOOL_STOP_PORT,
        TOOLS_TURN_CONTEXT_PORT,
    )
    from runtime_wiring import wire_agent_ports, wire_gateway_ports

    cp5_slots = (
        PROTOCOL1_TASK_STOP_PORT,
        PROTOCOL1_ACCESS_DECISION_PORT,
        PROTOCOL1_TASK_STEERING_PORT,
        PROTOCOL1_TOOL_SETUP_EXPIRY_PORT,
        PROTOCOL1_WORK_HOOKS_PORT,
        PROTOCOL1_RECOVERY_HOOKS_PORT,
        TOOLS_TURN_CONTEXT_PORT,
        TOOLS_TOOL_STOP_PORT,
        RECORD_BUSY_ENRICHMENT_PORT,
        EXTERNAL_SKILLS_SYNC_PORT,
    )
    for slot in cp5_slots:
        with pytest.raises(UnwiredPortError):
            slot.require()

    # C07: Unwired Protocol 1 hook resolvers raise UnwiredPortError (a RuntimeError subclass)
    # so existing defer-and-retry paths in durable receivers stay intact.
    for resolver in (
        protocol1_control_work._resolve_task_stop_executor,
        protocol1_control_work._resolve_access_decision_handler,
        protocol1_control_work._resolve_person_guidance_hook,
        protocol1_control_work._resolve_task_steering_hooks,
        protocol1_work._resolve_expired_tool_setup_handler,
        protocol1_work._resolve_expired_delegation_handler,
        protocol1_work._resolve_pool_root_finalizer,
        protocol1_work._resolve_confirmation_timeout_handback_handler,
        protocol1_work._resolve_protocol1_task_handback_handler,
        protocol1_work._resolve_fail_stale_after_confirm_handler,
        protocol1_work._resolve_adopt_approved_takeover_handler,
    ):
        with pytest.raises(UnwiredPortError) as exc_info:
            resolver()
        assert isinstance(exc_info.value, RuntimeError)

    # Wiring at startup (before attach_agent ever runs) binds every Protocol 1 hook and tool slot.
    wire_agent_ports()
    wire_gateway_ports()

    assert callable(protocol1_control_work._resolve_task_stop_executor())
    assert callable(protocol1_control_work._resolve_access_decision_handler())
    assert callable(protocol1_control_work._resolve_person_guidance_hook())
    rec, saved, mid_turn = protocol1_control_work._resolve_task_steering_hooks()
    assert callable(rec) and callable(saved) and callable(mid_turn)
    assert callable(protocol1_work._resolve_expired_tool_setup_handler())
    assert callable(protocol1_work._resolve_expired_delegation_handler())
    assert callable(protocol1_work._resolve_pool_root_finalizer())
    assert callable(protocol1_work._resolve_confirmation_timeout_handback_handler())
    assert callable(protocol1_work._resolve_protocol1_task_handback_handler())
    assert callable(protocol1_work._resolve_fail_stale_after_confirm_handler())
    assert callable(protocol1_work._resolve_adopt_approved_takeover_handler())

    # custom_tools DP7s slots round-trip cleanly.
    with TOOLS_TURN_CONTEXT_PORT.require().task_work("task_cp5"):
        assert TOOLS_TURN_CONTEXT_PORT.require().bound_task_id() == "task_cp5"
    stop = TOOLS_TOOL_STOP_PORT.require().create_tool_stop("agent_cp5", "task_cp5")
    assert callable(stop.process_group_recorder("shell"))
    assert callable(RECORD_BUSY_ENRICHMENT_PORT.require().refusal_details)
    assert callable(EXTERNAL_SKILLS_SYNC_PORT.require().sync_external_skill_repositories)


def test_cp6a_agent_service_ports_fail_closed_then_round_trip(
    clear_all_port_slots: None,
) -> None:
    """Cohesive DP6/DP8/DP12 agent-service PortSlots fail closed unwired, round-trip, and preserve defaults (C48-C50)."""
    from access_control._ports import (
        HISTORY_CLEANUP_PORT,
        RUNTIME_RESTART_SERVICE_PORT,
        RUNTIME_SETTINGS_SERVICE_PORT,
    )
    from custom_agents._ports import (
        BROKER_CREDENTIAL_METADATA_PORT,
        CONTEXT_DUMP_MAINTENANCE_PORT,
        CONVERSATION_ATTACHMENTS_PORT,
        CONVERSATION_FINALIZE_PORT,
        RUNTIME_TRACING_PORT,
        TEAM_VIEW_READER_FACTORY_PORT,
        TURN_CALLBACK_FACTORY_PORT,
    )
    from custom_agents.activity_callbacks import ActivityPhaseCallbackHandler
    from custom_agents.team_view_reader import TeamViewReader
    from runtime_wiring import wire_agent_ports

    cp6a_slots = (
        BROKER_CREDENTIAL_METADATA_PORT,
        RUNTIME_TRACING_PORT,
        CONTEXT_DUMP_MAINTENANCE_PORT,
        TURN_CALLBACK_FACTORY_PORT,
        TEAM_VIEW_READER_FACTORY_PORT,
        CONVERSATION_ATTACHMENTS_PORT,
        CONVERSATION_FINALIZE_PORT,
        HISTORY_CLEANUP_PORT,
        RUNTIME_RESTART_SERVICE_PORT,
        RUNTIME_SETTINGS_SERVICE_PORT,
    )
    for slot in cp6a_slots:
        with pytest.raises(UnwiredPortError):
            slot.require()

    wire_agent_ports()

    # DP6 credential metadata port
    assert callable(BROKER_CREDENTIAL_METADATA_PORT.require().read_credential_metadata_readonly)

    # DP12 tracing port
    tracing = RUNTIME_TRACING_PORT.require()
    trace_id, span_id = tracing.current_trace_context()
    assert trace_id is None or isinstance(trace_id, str)
    assert span_id is None or isinstance(span_id, str)
    with tracing.start_runtime_span("cp6a_test_span", enabled=False):
        pass

    # DP12 context-dump maintenance port
    dump_maint = CONTEXT_DUMP_MAINTENANCE_PORT.require()
    merged = dump_maint.merge_context_debug_dump_config(None)
    assert isinstance(merged, dict) and merged["enabled"] is False
    assert callable(dump_maint.prune_context_dumps)

    # DP12 turn callback factory port + C50 default preservation
    callbacks = TURN_CALLBACK_FACTORY_PORT.require()
    assert callable(callbacks.create_terminal_reasoning_handler())
    def noop_emit(*_a: object, **_kw: object) -> None:
        return None
    via_port_cb = callbacks.create_activity_phase_handler(emit_activity=noop_emit, task_id="task_cp6a")
    direct_cb = ActivityPhaseCallbackHandler(emit_activity=noop_emit, task_id="task_cp6a")
    assert getattr(via_port_cb, "thinking_debounce_seconds") == direct_cb.thinking_debounce_seconds
    assert getattr(via_port_cb, "thinking_max_chars") == direct_cb.thinking_max_chars

    # DP12 team-view reader factory port + C50 default preservation
    via_port_reader = TEAM_VIEW_READER_FACTORY_PORT.require().create_team_view_reader("team_cp6a")
    direct_reader = TeamViewReader("team_cp6a")
    assert getattr(via_port_reader, "_max_cursors") == direct_reader._max_cursors
    assert getattr(via_port_reader, "_max_inactive_sequences") == direct_reader._max_inactive_sequences
    assert getattr(via_port_reader, "_liveness_interval_seconds") == direct_reader._liveness_interval_seconds

    # DP8 cohesive ports
    att = CONVERSATION_ATTACHMENTS_PORT.require()
    assert callable(att.task_attachments_inventory)
    assert callable(att.locate_upload)
    assert callable(att.resolve_agent_blob_store)

    fin = CONVERSATION_FINALIZE_PORT.require()
    assert callable(fin.maybe_notify_conversation_summary_trimmed)
    assert callable(fin.finalize_conversation_turn)

    assert callable(HISTORY_CLEANUP_PORT.require().create_history_cleanup_service)
    assert callable(RUNTIME_RESTART_SERVICE_PORT.require().create_runtime_restart_service)
    assert callable(RUNTIME_SETTINGS_SERVICE_PORT.require().create_runtime_settings_service)


def test_cp6b_team_services_task_activity_port_fail_closed_and_defaults(
    clear_all_port_slots: None,
) -> None:
    """CP6b TASK_ACTIVITY_READER_FACTORY_PORT fails closed unwired, round-trips, and preserves defaults (C50)."""
    from runtime_wiring import wire_team_services_ports
    from team_services._ports import TASK_ACTIVITY_READER_FACTORY_PORT
    from team_services.task_activity import TaskActivityReader

    with pytest.raises(UnwiredPortError):
        TASK_ACTIVITY_READER_FACTORY_PORT.require()

    wire_team_services_ports()
    via_port = TASK_ACTIVITY_READER_FACTORY_PORT.require().create_task_activity_reader(team_id="team_cp6b")
    direct = TaskActivityReader(team_id="team_cp6b")
    assert getattr(via_port, "_activity_max_len") == direct._activity_max_len
    assert callable(via_port.read_root)
    assert callable(via_port.read_roots)


def test_cp6c_agent_tools_runtime_ports_fail_closed_then_round_trip(
    clear_all_port_slots: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CP6c DP5/DP7a agent-tool runtime PortSlots fail closed unwired, round-trip, and preserve defaults (C57-C59)."""
    import asyncio
    from types import SimpleNamespace
    from pydantic import ValidationError

    from access_control._ports import EXECUTION_CONTROL_SERVICE_FACTORY_PORT
    from custom_agents._ports import (
        DEFAULT_TOOLS_CATALOG_PORT,
        EXECUTION_LANES_RUNTIME_PORT,
        MCP_SERVER_LOADER_PORT,
        SENT_FILES_PORT,
        SKILL_CATALOG_RUNTIME_PORT,
        TOOL_SETUP_RUN_PORT,
    )
    from custom_agents._ports import FILTERED_TOOL_RESULT_CONTEXT_PORT
    from custom_agents.skill_installation import SkillInstallScanEvidence
    from runtime_wiring import wire_agent_ports

    # C57: Pydantic plan validation uses access_catalog.skill_manifest directly and never raises UnwiredPortError.
    with pytest.raises(ValidationError):
        SkillInstallScanEvidence.model_validate_json('{"report_sha256": "not-a-sha256"}')

    cp6c_slots = (
        DEFAULT_TOOLS_CATALOG_PORT,
        EXECUTION_LANES_RUNTIME_PORT,
        TOOL_SETUP_RUN_PORT,
        SKILL_CATALOG_RUNTIME_PORT,
        FILTERED_TOOL_RESULT_CONTEXT_PORT,
        SENT_FILES_PORT,
        MCP_SERVER_LOADER_PORT,
        EXECUTION_CONTROL_SERVICE_FACTORY_PORT,
    )
    for slot in cp6c_slots:
        with pytest.raises(UnwiredPortError):
            slot.require()

    wire_agent_ports()

    cat = DEFAULT_TOOLS_CATALOG_PORT.require().builtin_tool_catalog()
    assert cat is not None
    assert DEFAULT_TOOLS_CATALOG_PORT.require().default_tool_labels(()) == []
    assert callable(EXECUTION_LANES_RUNTIME_PORT.require().lane_of)
    assert callable(SKILL_CATALOG_RUNTIME_PORT.require().repair_agent_skill_catalog)
    merged = FILTERED_TOOL_RESULT_CONTEXT_PORT.require().merge_inner_loop_context_config(None)
    assert isinstance(merged, dict) and merged["enabled"] is True
    assert callable(SENT_FILES_PORT.require().keep_sent_files)
    assert MCP_SERVER_LOADER_PORT.require().server_loader(
        SimpleNamespace(strands_runtime=SimpleNamespace(strands_parts=None))
    ) is None
    assert callable(EXECUTION_CONTROL_SERVICE_FACTORY_PORT.require().create_managed_execution_control)

    # C50/C59: ToolSetupRunPort omits None optional kwargs so implementation defaults remain single source of truth.
    captured_calls: list[dict[str, object]] = []

    async def fake_on_access_decided(agent: object, request: object, **kw: object) -> bool:
        captured_calls.append({"fn": "on_access_decided", "kwargs": dict(kw)})
        return True

    async def fake_resume_ended(agent: object, **kw: object) -> int:
        captured_calls.append({"fn": "resume_ended_setup_runs", "kwargs": dict(kw)})
        return 0

    import custom_agents.tool_setup_run_runtime as setup_rt

    monkeypatch.setattr(setup_rt, "on_access_decided", fake_on_access_decided)
    monkeypatch.setattr(setup_rt, "resume_ended_setup_runs", fake_resume_ended)
    assert asyncio.run(TOOL_SETUP_RUN_PORT.require().on_access_decided(object(), object())) is True
    assert asyncio.run(TOOL_SETUP_RUN_PORT.require().resume_ended_setup_runs(object())) == 0
    assert captured_calls == [
        {"fn": "on_access_decided", "kwargs": {}},
        {"fn": "resume_ended_setup_runs", "kwargs": {}},
    ]


def test_cp6d_agent_coordination_ports_fail_closed_then_round_trip(
    clear_all_port_slots: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """All CP6d DP5/DP2t/DP9s/DP3/DP4 coordination PortSlots fail closed unwired, round-trip, and omit None kwargs."""
    from runtime_wiring.agent_coordination import AGENT_COORDINATION_PORT_SLOTS
    from runtime_wiring import wire_agent_ports

    for slot in AGENT_COORDINATION_PORT_SLOTS:
        with pytest.raises(UnwiredPortError):
            slot.require()

    wire_agent_ports()

    for slot in AGENT_COORDINATION_PORT_SLOTS:
        assert slot.require() is not None

    from custom_agents._ports import (
        HEARTBEAT_STORE_PORT,
        PROTOCOL1_CONTROL_WORK_PORT,
        TOOL_FUNCTIONS_CATALOG_PORT,
    )

    assert HEARTBEAT_STORE_PORT.require().extract_active_heartbeat_tasks("## Active Tasks\n- Check status") == [
        "Check status"
    ]

    # C50/C59: Verify CP6d adapters omit None optional kwargs so implementation defaults are preserved.
    seen_kwargs: list[dict[str, object]] = []

    def fake_functions_of_tools(catalog: object, tool_ids: object, **kw: object) -> set[str]:
        seen_kwargs.append(dict(kw))
        return set()

    def fake_pending_takeover(agent: object, task_id: str, **kw: object) -> None:
        seen_kwargs.append(dict(kw))
        return None

    import access_catalog.tool_functions as tf_mod
    import custom_agents.protocol1_control_work as p1cw_mod

    monkeypatch.setattr(tf_mod, "functions_of_tools", fake_functions_of_tools)
    monkeypatch.setattr(p1cw_mod, "pending_takeover_from_holder", fake_pending_takeover)
    assert TOOL_FUNCTIONS_CATALOG_PORT.require().functions_of_tools(object(), ()) == set()
    assert PROTOCOL1_CONTROL_WORK_PORT.require().pending_takeover_from_holder(object(), "t1") is None
    assert seen_kwargs == [{}, {}]


@pytest.mark.asyncio
async def test_cp6e_task_runtime_and_skill_acquisition_ports_fail_closed_and_omit_none_kwargs(
    clear_all_port_slots: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CP6e DP4 task-runtime ports and SKILL_ACQUISITION_PORT fail closed, bind, and omit None optional kwargs."""
    from pathlib import Path
    from access_control._ports import SKILL_ACQUISITION_PORT
    from custom_agents._ports import (
        PAUSED_WAIT_RESUME_PORT,
        PENDING_REPORT_RUNTIME_PORT,
        TASK_FAILURE_REPLY_PORT,
        TASK_MANAGER_CUSTODY_PORT,
        TASK_STATE_TRANSITIONS_PORT,
        TASK_TERMINALIZATION_PORT,
    )
    from runtime_wiring import wire_agent_ports
    from runtime_wiring.task_runtime import TASK_RUNTIME_PORT_SLOTS

    for slot in (*TASK_RUNTIME_PORT_SLOTS, SKILL_ACQUISITION_PORT):
        with pytest.raises(UnwiredPortError):
            slot.require()

    wire_agent_ports()

    for slot in (*TASK_RUNTIME_PORT_SLOTS, SKILL_ACQUISITION_PORT):
        assert slot.require() is not None

    seen_kwargs: list[dict[str, object]] = []

    def fake_clone(url: str, dest: Path, **kw: object) -> str:
        seen_kwargs.append(dict(kw))
        return "0" * 40

    def fake_scan(root: Path, *, scanner_executable: str, **kw: object) -> object:
        seen_kwargs.append(dict(kw))
        return object()

    async def fake_finish_unarchived(agent: object, now_ts: str, **kw: object) -> list[object]:
        seen_kwargs.append(dict(kw))
        return []

    async def fake_mark_notified(agent: object, manager: object, task_id: str, **kw: object) -> None:
        seen_kwargs.append(dict(kw))

    def fake_clear_blocker(manager: object, task_id: str, answers: object, **kw: object) -> tuple[bool, None]:
        seen_kwargs.append(dict(kw))
        return False, None

    def fake_drop_held(agent: object, task_id: str, **kw: object) -> list[dict[str, object]]:
        seen_kwargs.append(dict(kw))
        return []

    def fake_can_drop(manager: object, task_id: str, **kw: object) -> bool:
        seen_kwargs.append(dict(kw))
        return False

    async def fake_resume_from_note(
        agent: object,
        *,
        task_id: str,
        kind: str,
        wait_id: str,
        note: str,
        history: str,
        history_details: dict[str, object],
        **kw: object,
    ) -> bool:
        seen_kwargs.append(dict(kw))
        return True

    import custom_agents.paused_wait_resume as pwr_mod
    import custom_agents.pending_report_runtime as prr_mod
    import custom_agents.skill_repository as sr_mod
    import custom_agents.task_manager as tm_mod
    import custom_agents.task_state_transitions as tst_mod
    import custom_agents.task_terminalization_runtime as ttr_mod

    monkeypatch.setattr(sr_mod, "clone_public_github_repository", fake_clone)
    monkeypatch.setattr(sr_mod, "scan_skill_with_skillspector", fake_scan)
    monkeypatch.setattr(ttr_mod, "finish_unarchived_terminal_tasks", fake_finish_unarchived)
    monkeypatch.setattr(ttr_mod, "mark_requester_notified_best_effort", fake_mark_notified)
    monkeypatch.setattr(tst_mod, "clear_answered_blocker_with_resume_note", fake_clear_blocker)
    monkeypatch.setattr(prr_mod, "drop_held_actions_for_custody_loss", fake_drop_held)
    monkeypatch.setattr(tm_mod, "can_drop_protocol1_task", fake_can_drop)
    monkeypatch.setattr(pwr_mod, "resume_from_note", fake_resume_from_note)

    SKILL_ACQUISITION_PORT.require().clone_public_github_repository("https://github.com/o/r", Path("/tmp/x"))
    SKILL_ACQUISITION_PORT.require().scan_skill_with_skillspector(Path("/tmp/x"), scanner_executable="s")
    await TASK_TERMINALIZATION_PORT.require().finish_unarchived_terminal_tasks(object(), "2026-01-01T00:00:00Z")
    await TASK_FAILURE_REPLY_PORT.require().mark_requester_notified_best_effort(object(), object(), "t1")
    TASK_STATE_TRANSITIONS_PORT.require().clear_answered_blocker_with_resume_note(object(), "t1", ())
    PENDING_REPORT_RUNTIME_PORT.require().drop_held_actions_for_custody_loss(object(), "t1")
    TASK_MANAGER_CUSTODY_PORT.require().can_drop_protocol1_task(object(), "t1")
    await PAUSED_WAIT_RESUME_PORT.require().resume_from_note(
        object(),
        task_id="t1",
        kind="k",
        wait_id="w1",
        note="n",
        history="h",
        history_details={},
    )
    assert seen_kwargs == [{}, {}, {}, {}, {}, {}, {}, {}]


def test_c60_detached_context_clears_active_action_telemetry_after_wiring(
    clear_all_port_slots: None,
) -> None:
    """Inverting access_runtime -> runtime_hosting.turn_context keeps detached_context() clearing telemetry."""
    import custom_agents.pending_work_runtime  # noqa: F401 - single DP4 registration site (C67)
    from custom_agents.access_runtime import ACTIVE_ACTION_TELEMETRY_CONTEXT_VAR
    from runtime_hosting.turn_context import detached_context
    from runtime_wiring import wire_agent_ports

    wire_agent_ports()
    token = ACTIVE_ACTION_TELEMETRY_CONTEXT_VAR.set((("call_1", {"tool": "demo"}),))
    try:
        assert ACTIVE_ACTION_TELEMETRY_CONTEXT_VAR.get() == (("call_1", {"tool": "demo"}),)
        detached = detached_context()
        assert detached.run(ACTIVE_ACTION_TELEMETRY_CONTEXT_VAR.get) == ()
        assert ACTIVE_ACTION_TELEMETRY_CONTEXT_VAR.get() == (("call_1", {"tool": "demo"}),)
    finally:
        ACTIVE_ACTION_TELEMETRY_CONTEXT_VAR.reset(token)


def test_fresh_interpreter_process_kinds_fail_closed_and_wire_completely() -> None:
    """In a fresh Python interpreter (no conftest.py), every ProcessKind fails closed then wires cleanly."""
    import subprocess
    import sys

    script = """
from runtime_wiring.bootstrap import assert_ports_wired, clear_all_ports, wire_ports
from ua_kernel.ports.errors import ProcessKind, UnwiredPortError

for kind in ProcessKind:
    clear_all_ports()
    try:
        assert_ports_wired(kind)
    except UnwiredPortError:
        pass
    else:
        raise AssertionError(f"{kind} did not fail closed before wiring")
    wire_ports(kind)
    assert_ports_wired(kind)
print("OK", len(ProcessKind))
"""
    res = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert res.returncode == 0, f"Fresh-interpreter wiring check failed:\n{res.stdout}\n{res.stderr}"
    assert "OK " in res.stdout


def test_execution_ssh_broker_port_and_adapter_preserve_concrete_defaults() -> None:
    """F6: ToolCatalogPort and its runtime_wiring adapter must match call_execution_ssh_broker_sync defaults."""
    import inspect

    from custom_tools.broker_execution_ssh import call_execution_ssh_broker_sync
    from runtime_wiring.agent_tools import _ToolCatalogAdapter
    from ua_kernel.ports.tool_catalog import ToolCatalogPort

    concrete_sig = inspect.signature(call_execution_ssh_broker_sync)
    port_sig = inspect.signature(ToolCatalogPort.call_execution_ssh_broker_sync)
    adapter_sig = inspect.signature(_ToolCatalogAdapter.call_execution_ssh_broker_sync)

    assert concrete_sig.parameters["timeout_seconds"].default == 60.0
    assert port_sig.parameters["timeout_seconds"].default == concrete_sig.parameters["timeout_seconds"].default
    assert adapter_sig.parameters["timeout_seconds"].default == concrete_sig.parameters["timeout_seconds"].default
    for param_name, concrete_param in concrete_sig.parameters.items():
        if param_name in port_sig.parameters and concrete_param.default is not inspect.Parameter.empty:
            assert port_sig.parameters[param_name].default == concrete_param.default, (
                f"ToolCatalogPort.call_execution_ssh_broker_sync.{param_name} default drifted"
            )
            assert adapter_sig.parameters[param_name].default == concrete_param.default, (
                f"_ToolCatalogAdapter.call_execution_ssh_broker_sync.{param_name} default drifted"
            )


def test_authority_wire_ports_reads_real_agent_catalog_in_fresh_interpreter(tmp_path: Path) -> None:
    """C71: wire_authority_ports() keeps heavy upper-layer packages out at startup and serves catalog_agent_types() cleanly."""
    import subprocess
    import sys

    from runtime_settings.instance_config import GatewayInstanceConfig

    instance_root = tmp_path / "authority_instance"
    instance_root.mkdir()
    config = GatewayInstanceConfig.create(
        instance_name="authority-catalog-test",
        instance_root=str(instance_root),
        team_id="team_auth",
        timezone="UTC",
    )
    config_path = instance_root / "instance_config.yaml"
    config.save(config_path)

    probe = f"""
import io
import logging
import sys
from pathlib import Path

from runtime_wiring.bootstrap import wire_authority_ports

wire_authority_ports()

# Heavy upper-layer packages and custom_agents.agent_catalog must remain unloaded at startup.
forbidden_at_startup = (
    "custom_agents.agent_catalog",
    "custom_tools",
    "assistant_gateway",
    "team_services",
    "strands",
)
loaded_at_startup = [
    m for m in sys.modules
    if any(m == pkg or m.startswith(pkg + ".") for pkg in forbidden_at_startup)
]
assert loaded_at_startup == [], f"Unexpected startup imports in AUTHORITY: {{loaded_at_startup}}"

log_stream = io.StringIO()
handler = logging.StreamHandler(log_stream)
root_logger = logging.getLogger()
root_logger.addHandler(handler)
root_logger.setLevel(logging.DEBUG)

from installation_authority.process import catalog_agent_types
from runtime_settings.instance_config import GatewayInstanceConfig

cfg = GatewayInstanceConfig.load(Path({str(config_path)!r}))
agent_types = catalog_agent_types(cfg)
logs = log_stream.getvalue()
assert "authority_catalog_unreadable" not in logs, f"Catalog read logged failure: {{logs}}"
assert "TeamArchitect" in agent_types, f"Missing TeamArchitect in {{sorted(agent_types)}}"
assert "MemReviewAgent" in agent_types, f"Missing MemReviewAgent in {{sorted(agent_types)}}"
assert "CodeWritingAgent" in agent_types, f"Missing CodeWritingAgent in {{sorted(agent_types)}}"
assert len(agent_types) >= 10, f"Expected all release catalog types, got {{sorted(agent_types)}}"
print("OK", len(agent_types))
"""
    res = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert res.returncode == 0, f"Fresh-interpreter authority catalog probe failed:\n{res.stdout}\n{res.stderr}"
    assert "OK " in res.stdout


def test_process_kind_wiring_groups_match_required_for_exactly() -> None:
    """C72: Every slot required for ProcessKind K sits in a group K loads, and every loaded group has >=1 slot for K."""
    from runtime_wiring.bootstrap import _GROUP_LOADERS_BY_KIND, _slots_for_kind, all_port_slots
    from ua_kernel.ports.errors import ProcessKind

    all_slots = all_port_slots()
    for kind in ProcessKind:
        loaded_names = {slot.name for slot in _slots_for_kind(kind)}
        required_names = {slot.name for slot in all_slots if kind in slot.required_for}
        missing_from_groups = sorted(required_names - loaded_names)
        assert missing_from_groups == [], (
            f"ProcessKind.{kind.name} requires slots outside its loaded wiring groups: {missing_from_groups}"
        )

        for loader in _GROUP_LOADERS_BY_KIND[kind]:
            group_slots, _ = loader()
            needed_in_group = [slot.name for slot in group_slots if kind in slot.required_for]
            assert needed_in_group, (
                f"ProcessKind.{kind.name} loads wiring group {loader.__name__} with zero slots required for it"
            )
