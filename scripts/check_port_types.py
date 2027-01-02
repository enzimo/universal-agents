"""Single canonical strict-mypy check for all cross-layer ports, slots, wiring, moved modules, and consumers (A5, C22, C53, C58)."""

from __future__ import annotations

import ast
import importlib.util
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

STRICT_PORT_MYPY_TARGETS: tuple[str, ...] = (
    "ua_kernel/ports",
    "ua_kernel/port_slot.py",
    "ua_kernel/access_tool_names.py",
    "ua_kernel/agent_constants.py",
    "ua_kernel/agent_instructions.py",
    "ua_kernel/agent_request_errors.py",
    "ua_kernel/credential_scopes.py",
    "ua_kernel/execution_constants.py",
    "ua_kernel/fd_wait.py",
    "ua_kernel/mcp_contracts.py",
    "ua_kernel/model_request_options.py",
    "ua_kernel/nats_service_config.py",
    "ua_kernel/provider_errors.py",
    "ua_kernel/schedule_worker_defaults.py",
    "ua_kernel/shared_work_text.py",
    "ua_kernel/skill_metadata.py",
    "ua_kernel/ssh_network.py",
    "ua_kernel/storage_backends.py",
    "ua_kernel/task_errors.py",
    "ua_kernel/task_wait_limit.py",
    "ua_kernel/team_services_errors.py",
    "ua_kernel/telemetry_context.py",
    "ua_kernel/tool_action_keys.py",
    "ua_kernel/tool_presentation_names.py",
    "ua_kernel/turn_errors.py",
    "custom_messages/contracts/chat_commands.py",
    "custom_messages/contracts/mcp_hosting_v1.py",
    "custom_messages/contracts/model_key_errors.py",
    "custom_messages/contracts/objective_errors.py",
    "custom_messages/contracts/task_control_v1.py",
    "custom_messages/contracts/tool_catalog_view.py",
    "custom_messages/decisions_ahead.py",
    "custom_messages/endpoints.py",
    "custom_messages/research_names.py",
    "custom_messages/team_view_keys.py",
    "custom_messages/wire_helpers.py",
    "custom_messages/wire_text.py",
    "custom_transport/bundled_nats_monitor.py",
    "storage/_ports.py",
    "storage/command_outcomes.py",
    "storage/coordination_check_queries.py",
    "storage/deferred_messages_sql.py",
    "storage/ledger_facts.py",
    "storage/protocol1_durable_types.py",
    "storage/repository_base.py",
    "storage/row_codecs.py",
    "storage/schedule_change_types.py",
    "storage/schedule_ids.py",
    "storage/sql_dialect.py",
    "storage/stuck_work_types.py",
    "storage/task_activity_types.py",
    "storage/team_custody_fsm.py",
    "storage/team_custody_rules.py",
    "storage/work_ledger_types.py",
    "runtime_settings/_ports.py",
    "runtime_settings/approval_cutover.py",
    "runtime_settings/code_sandbox_contract.py",
    "runtime_settings/requester_waits.py",
    "runtime_settings/task_blocker_rules.py",
    "runtime_settings/timed_wait_rules.py",
    "installation_authority/_ports.py",
    "instance_upgrades/registry.py",
    "access_catalog/_ports.py",
    "access_catalog/default_tools.py",
    "access_catalog/skill_manifest.py",
    "access_catalog/tool_call_limits.py",
    "access_catalog/tool_use_unwrap.py",
    "access_control/_ports.py",
    "access_control/call_arg_rules",
    "access_control/change_service_ports.py",
    "access_control/execution_control_port.py",
    "access_control/proposals.py",
    "access_control/schedule_ownership.py",
    "mcp_control/broker_config.py",
    "runtime_hosting/_ports.py",
    "runtime_hosting/execution_lanes.py",
    "secure_tools/_ports.py",
    "secure_tool_broker/_ports.py",
    "custom_agents/_agent_service_ports.py",
    "custom_agents/_coordination_ports.py",
    "custom_agents/_ports.py",
    "custom_agents/_task_runtime_ports.py",
    "custom_agents/agent_runtime_state.py",
    "custom_agents/protocol1_work_bridge",
    "assistant_gateway/_ports.py",
    "custom_tools/_ports.py",
    "custom_tools/comms_tools.py",
    "custom_tools/tool_stop.py",
    "team_services/_ports.py",
    "team_transfer/review_cleanup.py",
    "runtime_wiring",
    "tests/port_conformance_check.py",
)

# Shrink-only baseline of pre-existing mypy error counts on base commit 226a1a20a for
# auto-discovered port-consumer modules (C53, C58). Any unlisted consumer must have 0 errors;
# any increase fails immediately, and any decrease requires lowering the recorded baseline.
CONSUMER_MYPY_ERROR_BASELINE: dict[str, int] = {
    "assistant_gateway/onboarding_web/server.py": 1,
    "custom_agents/agent_catalog.py": 4,
    "custom_agents/agent_host.py": 12,
    "custom_agents/call_access_checks.py": 2,
    "custom_agents/context_engine/default.py": 3,
    "custom_agents/control_runtime.py": 3,
    "custom_agents/delegation_runtime.py": 11,
    "custom_agents/filtered_tool_result_context.py": 5,
    "custom_agents/generated_agent_provisioning.py": 2,
    "custom_agents/lead_steering_runtime.py": 2,
    "custom_agents/live_controls.py": 6,
    "custom_agents/mcp_hosting_changes.py": 2,
    "custom_agents/model_failover_runtime.py": 10,
    "custom_agents/person_model_runtime.py": 1,
    "custom_agents/protocol1_work.py": 1,
    "custom_agents/relayed_task_controls.py": 1,
    "custom_agents/runtime_configuration_context.py": 19,
    "custom_agents/runtime_settings_service.py": 17,
    "custom_agents/scheduled_runtime.py": 8,
    "custom_agents/sdk/strands/mcp.py": 2,
    "custom_agents/sdk/strands/skills.py": 6,
    "custom_agents/sdk/strands/turn.py": 3,
    "custom_agents/skill_installation.py": 1,
    "custom_agents/strands_agent.py": 83,
    "custom_agents/strands_team.py": 6,
    "custom_agents/structured_llm_messages.py": 2,
    "custom_agents/subtask_watchdog_runtime.py": 21,
    "custom_agents/task_message_runtime.py": 15,
    "custom_agents/task_steering_runtime.py": 1,
    "custom_agents/team_config_helpers.py": 3,
    "custom_agents/tool_calling.py": 1,
    "custom_agents/tool_result_offloader.py": 6,
    "custom_agents/turn_action_outbox_runtime.py": 21,
    "custom_agents/worker_interruption_escalation.py": 2,
    "custom_agents/worker_steering_hold.py": 2,
    "installation_authority/process.py": 2,
    "runtime_settings/instance_config.py": 6,
}

_EXCLUDED_TOP_LEVEL_DIRS = frozenset({"tests", "scripts", "vulture_whitelist", "build", "dist", "runtime_wiring"})


def _discover_port_consumers() -> list[str]:
    """Find every production Python module that imports a ``*_PORT`` slot from a ``*_ports`` module."""
    consumers: list[str] = []
    for path in sorted(REPO_ROOT.rglob("*.py")):
        rel_parts = path.relative_to(REPO_ROOT).parts
        if any(part.startswith(".") for part in rel_parts) or rel_parts[0] in _EXCLUDED_TOP_LEVEL_DIRS:
            continue
        if path.name == "_ports.py" or path.name.endswith("_ports.py"):
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        imports_port = False
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.ImportFrom)
                and node.module
                and (node.module == "_ports" or node.module.endswith("._ports") or node.module.endswith("_ports"))
                and any(alias.name.endswith("_PORT") for alias in node.names)
            ):
                imports_port = True
                break
        if imports_port:
            consumers.append(path.relative_to(REPO_ROOT).as_posix())
    return consumers


def _mypy_command() -> list[str]:
    """Prefer ``sys.executable -m mypy`` so relocated venvs do not rely on console-script shebangs."""
    if importlib.util.find_spec("mypy") is not None:
        return [sys.executable, "-m", "mypy"]
    mypy_exe = Path(sys.executable).with_name("mypy")
    return [str(mypy_exe) if mypy_exe.is_file() else "mypy"]


def _check_consumers(mypy_cmd: list[str]) -> int:
    consumers = _discover_port_consumers()
    assert consumers, "Port-consumer auto-discovery found zero modules"
    cmd = [*mypy_cmd, "--follow-imports=silent", "--no-error-summary", *consumers]
    res = subprocess.run(cmd, cwd=REPO_ROOT, capture_output=True, text=True, check=False)
    if res.returncode not in (0, 1):
        # mypy exits 0 when clean and 1 with type errors. Anything else means it did not
        # finish (a crash, a bad option, a file that does not parse). Counting the errors
        # it printed would then read as every baseline having shrunk and advise lowering them.
        print(f"Port-consumer mypy run did not finish (exit status {res.returncode}):", file=sys.stderr)
        sys.stderr.write(res.stdout)
        sys.stderr.write(res.stderr)
        return res.returncode if res.returncode > 0 else 1
    actual_counts: dict[str, int] = {}
    errors_by_file: dict[str, list[str]] = {}
    for line in res.stdout.splitlines():
        if ": error:" in line:
            rel = line.split(":", 1)[0]
            actual_counts[rel] = actual_counts.get(rel, 0) + 1
            errors_by_file.setdefault(rel, []).append(line)

    grew: list[str] = []
    for rel in sorted(actual_counts):
        expected = CONSUMER_MYPY_ERROR_BASELINE.get(rel, 0)
        if actual_counts[rel] > expected:
            grew.append(f"  {rel}: {actual_counts[rel]} errors (baseline {expected})")
            for err_line in errors_by_file[rel][:10]:
                grew.append(f"    {err_line}")

    shrank: list[str] = []
    consumer_set = set(consumers)
    for rel, expected in sorted(CONSUMER_MYPY_ERROR_BASELINE.items()):
        if rel not in consumer_set:
            shrank.append(f"  {rel}: no longer a port consumer (baseline {expected}) — remove")
        elif actual_counts.get(rel, 0) < expected:
            shrank.append(f"  {rel}: {actual_counts.get(rel, 0)} errors (baseline {expected}) — lower baseline")

    if grew:
        print("Port-consumer mypy error count increased (C53/C58):", file=sys.stderr)
        print("\n".join(grew), file=sys.stderr)
        return 1
    if shrank:
        print("Port-consumer mypy error count shrank — tighten CONSUMER_MYPY_ERROR_BASELINE:", file=sys.stderr)
        print("\n".join(shrank), file=sys.stderr)
        return 1

    print(
        f"Port-consumer mypy gate passed: {len(consumers)} auto-discovered consumer modules checked "
        f"(0 regressions above base-commit baseline)."
    )
    return 0


def main() -> int:
    mypy_cmd = _mypy_command()
    strict_cmd = [
        *mypy_cmd,
        "--strict",
        "--follow-imports=silent",
        *STRICT_PORT_MYPY_TARGETS,
    ]
    strict_res = subprocess.run(strict_cmd, cwd=REPO_ROOT, check=False)
    if strict_res.returncode != 0:
        return strict_res.returncode
    return _check_consumers(mypy_cmd)


if __name__ == "__main__":
    raise SystemExit(main())
