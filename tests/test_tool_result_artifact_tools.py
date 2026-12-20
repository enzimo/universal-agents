from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.task_work_support import bind_task
from ua_kernel.instance_layout import InstanceLayout
from tests.change_approval_support import use_signed_contexts


@pytest.fixture(autouse=True)
def own_agent(tmp_path, monkeypatch):
    from custom_tools import runtime_context, tool_result_artifact_tools as tools

    # The tool finds state/tool_results through the agent's instance root
    # (runtime_layout), so both lookups must return the same fake agent.
    # Tasks name their person only through a gateway-signed context.
    use_signed_contexts(monkeypatch)
    agent = SimpleNamespace(
        id="agent-1",
        team_id="team-1",
        instance_root=str(tmp_path),
        authorization_config={"enabled": False},
        task_manager=SimpleNamespace(current_task_id="task-1"),
    )
    monkeypatch.setattr(tools, "get_agent_ref", lambda: agent)
    monkeypatch.setattr(runtime_context, "get_agent_ref", lambda: agent)
    bind_task("task-1")  # the tool calls work for this task (tests.task_work_support)
    return agent


def _tool_results_dir(tmp_path: Path) -> Path:
    return InstanceLayout.at(tmp_path).tool_results_dir


def _payload(result):
    return json.loads(result["content"][0]["text"])


def _write_manifest(tmp_path: Path, *, binary: bool = False) -> Path:
    artifact_dir = _tool_results_dir(tmp_path) / "task-1" / "artifact-1"
    artifact_dir.mkdir(parents=True)
    text_block = artifact_dir / "block_0.txt"
    text_block.write_text("alpha\nneedle one\nbeta\nneedle two\ngamma\n", encoding="utf-8")
    blocks = [
        {
            "index": 0,
            "content_type": "text/plain",
            "path": str(text_block),
            "bytes": text_block.stat().st_size,
            "chars": len(text_block.read_text(encoding="utf-8")),
        }
    ]
    if binary:
        binary_block = artifact_dir / "block_1.png"
        binary_block.write_bytes(b"abc")
        blocks.append(
            {
                "index": 1,
                "content_type": "image/png",
                "path": str(binary_block),
                "bytes": binary_block.stat().st_size,
                "chars": 0,
            }
        )
    manifest = {
        "manifest_version": 1,
        "created_at": "2026-05-06T00:00:00+00:00",
        "reason": "max_tool_result_tokens_per_call_exceeded",
        "task_id": "task-1",
        "agent_id": "agent-1",
        "team_id": "team-1",
        "conversation_id": "conversation-1",
        "tool_name": "large_tool",
        "tool_use_id": "tool_large",
        "original_tokens": 123,
        "original_chars": 456,
        "max_tool_result_tokens_per_call": 100,
        "blocks": blocks,
    }
    manifest_path = artifact_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest_path


def test_inspect_tool_result_artifact_manifest_and_bounded_reads(tmp_path, monkeypatch):
    from custom_tools.tool_result_artifact_tools import inspect_tool_result_artifact

    manifest = _write_manifest(tmp_path)

    summary = _payload(inspect_tool_result_artifact(str(manifest), action="manifest"))
    assert summary["status"] == "success"
    assert summary["blocks"][0]["content_type"] == "text/plain"

    head = _payload(inspect_tool_result_artifact(str(manifest), action="head", max_lines=2, max_chars=100))
    assert [line["text"] for line in head["lines"]] == ["alpha", "needle one"]

    tail = _payload(inspect_tool_result_artifact(str(manifest), action="tail", max_lines=2, max_chars=100))
    assert [line["text"] for line in tail["lines"]] == ["needle two", "gamma"]

    range_payload = _payload(inspect_tool_result_artifact(str(manifest), action="read_range", start_line=2, max_lines=1))
    assert range_payload["lines"][0]["text"] == "needle one"

    grep = _payload(inspect_tool_result_artifact(str(manifest), action="grep", query="needle", max_lines=2, context_lines=0))
    assert grep["match_line_count"] == 2


def test_inspect_tool_result_artifact_rejects_non_artifact_paths(tmp_path, monkeypatch):
    from custom_tools.tool_result_artifact_tools import inspect_tool_result_artifact

    outside = tmp_path / "outside.manifest.json"
    outside.write_text("{}", encoding="utf-8")

    payload = _payload(inspect_tool_result_artifact(str(outside), action="manifest"))

    assert payload["status"] == "failed"
    assert payload["failure_reason"] == "path_outside_artifacts"


@pytest.mark.parametrize("field,value", [("agent_id", "other"), ("team_id", "other"), ("task_id", "other")])
def test_artifact_owner_is_checked(tmp_path, monkeypatch, own_agent, field, value):
    from custom_tools import tool_result_artifact_tools as tools
    manifest = _write_manifest(tmp_path)
    data = json.loads(manifest.read_text())
    data[field] = value
    manifest.write_text(json.dumps(data))
    assert _payload(tools.inspect_tool_result_artifact(str(manifest)))["failure_reason"] == "artifact_owner_required"


def test_artifact_cannot_read_block_in_another_manifest_directory(tmp_path, monkeypatch):
    from custom_tools import tool_result_artifact_tools as tools
    manifest = _write_manifest(tmp_path)
    other = manifest.parent.parent / "other.txt"
    other.write_text("private")
    data = json.loads(manifest.read_text())
    data["blocks"][0]["path"] = str(other)
    manifest.write_text(json.dumps(data))
    assert _payload(tools.inspect_tool_result_artifact(str(manifest), action="head"))["failure_reason"] == "block_path_invalid"


@pytest.mark.parametrize("owner,allowed", [("alice", True), ("bob", False)])
def test_prior_task_artifacts_are_isolated_by_user(tmp_path, monkeypatch, own_agent, owner, allowed):
    from custom_agents.task_manager import TaskManager
    from custom_messages.contracts.task_v1 import Task
    from custom_messages.contracts.routing_v1 import GatewayContext, MessageHeader, MessageMeta
    from custom_messages.enums import MessageMetaType, ProgressState
    from custom_tools import tool_result_artifact_tools as tools
    manager = TaskManager(db_path=str(tmp_path / "tasks.db"))
    manager.set_owner_identity("agent-1", "Worker", "team-1", "Worker")
    own_agent.task_manager = manager
    from tests.broker_access_support import signed_task_token

    for task_id, task_owner in [("past", owner), ("task-1", "alice")]:
        signed = signed_task_token(task_owner, team_id="team-1", roles=("member",), root_task_id=task_id)
        manager.add_task(Task(task_id=task_id, task_type=MessageMetaType.REQUEST, problem_statement="Work"), MessageHeader(), MessageMeta(gateway_context=GatewayContext(canonical_user_id=task_owner, task_context=signed)), owner_person_id=task_owner)
    manager.update_main_task_state("task-1", ProgressState.IN_PROGRESS, "2026-09-21T00:00:00Z")
    manifest = _write_manifest(tmp_path)
    data = json.loads(manifest.read_text())
    data["task_id"] = "past"
    manifest.write_text(json.dumps(data))
    assert (_payload(tools.inspect_tool_result_artifact(str(manifest)))["status"] == "success") == allowed
    manager._save_completed_task("past", "completed")
    manager.remove_task("past")
    assert (_payload(tools.inspect_tool_result_artifact(str(manifest)))["status"] == "success") == allowed


class _CharCountModel:
    async def count_tokens(self, messages, tool_specs=None, system_prompt=None, system_prompt_content=None):
        return max(1, len(json.dumps(messages, default=str)) // 4)


# -- a result deleted under the retention policy (custom_agents.saved_output_retention) --------


def _saved_result_folder(tmp_path: Path, days_ago: float) -> Path:
    """A result folder named like tool_result_offloader names it, written ``days_ago`` days ago."""

    from datetime import datetime, timedelta, timezone

    written = datetime.now(timezone.utc) - timedelta(days=days_ago)
    return _tool_results_dir(tmp_path) / "task-1" / f"{written:%Y%m%dT%H%M%SZ}_tooluse_1_large_tool_0123456789abcdef"


def test_inspect_tool_result_artifact_respects_artifact_repository_soft_deleted_held_and_purged_states(
    tmp_path: Path, own_agent
) -> None:
    """Soft-deleted, held, and purged tracked artifacts return non-retryable unavailable/deleted errors."""
    from types import SimpleNamespace

    from custom_tools.tool_result_artifact_tools import inspect_tool_result_artifact
    from storage.artifact_repository import (
        RETENTION_TRANSIENT,
        SqliteArtifactRepository,
        hold_person_artifacts_in_tx,
        restore_held_person_artifacts_in_tx,
    )
    from storage.sql_dialect import SQLITE

    repo = SqliteArtifactRepository(str(tmp_path / "artifacts.db"))
    own_agent.stores = SimpleNamespace(artifact_repository=repo)
    manifest = _write_manifest(tmp_path)
    art = repo.register_artifact(
        team_id="team-1",
        storage_path=str(manifest),
        owner_canonical_user_id="alice",
        owner_agent_id="agent-1",
        source_task_id="task-1",
        retention_class=RETENTION_TRANSIENT,
    )

    # 1. Active artifact reads normally.
    ok = _payload(inspect_tool_result_artifact(str(manifest), action="manifest"))
    assert ok["status"] == "success"

    # 2. Soft-deleted artifact (file STILL on disk!) returns deleted_by_retention with retryable=False.
    repo.soft_delete_artifact(art.artifact_id, team_id="team-1", verified_person_id="alice")
    soft_err = _payload(inspect_tool_result_artifact(str(manifest), action="manifest"))
    assert soft_err["status"] == "failed"
    assert soft_err["failure_reason"] == "deleted_by_retention"
    assert soft_err["retryable"] is False

    # 3. Restored artifact reads normally again.
    repo.restore_artifact(art.artifact_id, team_id="team-1", verified_person_id="alice")
    assert _payload(inspect_tool_result_artifact(str(manifest), action="manifest"))["status"] == "success"

    # 4. Held artifact (file STILL on disk!) returns artifact_unavailable with retryable=False.
    with repo._write() as conn:
        hold_person_artifacts_in_tx(conn, SQLITE, team_id="team-1", person_id="alice")
    held_err = _payload(inspect_tool_result_artifact(str(manifest), action="manifest"))
    assert held_err["status"] == "failed"
    assert held_err["failure_reason"] == "artifact_unavailable"
    assert held_err["retryable"] is False

    # 5. Restore from hold, soft-delete, purge, and unlink file: missing manifest reports deleted_by_retention.
    with repo._write() as conn:
        restore_held_person_artifacts_in_tx(conn, SQLITE, team_id="team-1", person_id="alice")
    repo.soft_delete_artifact(
        art.artifact_id,
        team_id="team-1",
        verified_person_id="alice",
        now_utc="2025-01-01T00:00:00+00:00",
    )
    repo.sweep_expired_artifacts(
        cutoffs_by_class={},
        soft_delete_grace_cutoff_utc="2026-01-01T00:00:00+00:00",
    )
    manifest.unlink()
    # Provide signed context for Alice so _missing_manifest authorizes her to see the purged status.
    from custom_agents.task_manager import TaskManager
    from custom_messages.contracts.routing_v1 import GatewayContext, MessageHeader, MessageMeta
    from custom_messages.contracts.task_v1 import Task
    from custom_messages.enums import MessageMetaType, ProgressState
    from tests.broker_access_support import signed_task_token

    manager = TaskManager(db_path=str(tmp_path / "tasks.db"))
    manager.set_owner_identity("agent-1", "Worker", "team-1", "Worker")
    own_agent.task_manager = manager
    signed = signed_task_token("alice", team_id="team-1", roles=("member",), root_task_id="task-1")
    manager.add_task(
        Task(task_id="task-1", task_type=MessageMetaType.REQUEST, problem_statement="Work"),
        MessageHeader(),
        MessageMeta(gateway_context=GatewayContext(canonical_user_id="alice", task_context=signed)),
        owner_person_id="alice",
    )
    manager.update_main_task_state("task-1", ProgressState.IN_PROGRESS, "2026-09-21T00:00:00Z")

    purged_err = _payload(inspect_tool_result_artifact(str(manifest), action="manifest"))
    assert purged_err["status"] == "failed"
    assert purged_err["failure_reason"] == "deleted_by_retention"
    assert purged_err["retryable"] is False
