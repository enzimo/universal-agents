"""Single canonical strict-mypy check for all cross-layer ports, slots, wiring, and moved modules (A5, C22)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

STRICT_PORT_MYPY_TARGETS: tuple[str, ...] = (
    "ua_kernel/ports",
    "ua_kernel/port_slot.py",
    "ua_kernel/access_tool_names.py",
    "ua_kernel/agent_constants.py",
    "ua_kernel/credential_scopes.py",
    "ua_kernel/execution_constants.py",
    "ua_kernel/fd_wait.py",
    "ua_kernel/mcp_contracts.py",
    "ua_kernel/model_request_options.py",
    "ua_kernel/nats_service_config.py",
    "ua_kernel/provider_errors.py",
    "ua_kernel/schedule_worker_defaults.py",
    "ua_kernel/shared_work_text.py",
    "ua_kernel/ssh_network.py",
    "ua_kernel/storage_backends.py",
    "ua_kernel/team_services_errors.py",
    "ua_kernel/turn_errors.py",
    "custom_messages/contracts/chat_commands.py",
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
    "storage/ledger_facts.py",
    "storage/protocol1_durable_types.py",
    "storage/task_activity_types.py",
    "runtime_settings/_ports.py",
    "runtime_settings/approval_cutover.py",
    "runtime_settings/code_sandbox_contract.py",
    "runtime_settings/task_blocker_rules.py",
    "runtime_settings/timed_wait_rules.py",
    "installation_authority/_ports.py",
    "instance_upgrades/registry.py",
    "access_catalog/_ports.py",
    "access_control/_ports.py",
    "access_control/call_arg_rules",
    "access_control/proposals.py",
    "access_control/schedule_ownership.py",
    "mcp_control/broker_config.py",
    "runtime_hosting/_ports.py",
    "secure_tools/_ports.py",
    "secure_tool_broker/_ports.py",
    "custom_agents/_ports.py",
    "custom_agents/agent_runtime_state.py",
    "assistant_gateway/_ports.py",
    "custom_tools/_ports.py",
    "custom_tools/comms_tools.py",
    "custom_tools/tool_stop.py",
    "team_services/_ports.py",
    "team_transfer/review_cleanup.py",
    "runtime_wiring",
)


def main() -> int:
    mypy_exe = Path(sys.executable).with_name("mypy")
    cmd = [
        str(mypy_exe) if mypy_exe.is_file() else "mypy",
        "--strict",
        "--follow-imports=silent",
        *STRICT_PORT_MYPY_TARGETS,
    ]
    completed = subprocess.run(cmd, cwd=REPO_ROOT, check=False)
    return completed.returncode


if __name__ == "__main__":
    raise SystemExit(main())
