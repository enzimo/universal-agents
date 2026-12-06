from __future__ import annotations

from pathlib import Path

import pytest

from custom_agents.context_engine import ContextAssemblyRequest
from custom_agents.memory_plugins.config import (
    normalize_memory_config,
)
from custom_agents.memory_plugins.manager import MemoryPluginManager
from custom_messages.contracts.routing_v1 import GatewayContext, MessageHeader, MessageMeta
from custom_messages.contracts.task_v1 import Task
from custom_messages.enums import MessageMetaType
from storage.pinned_memory_repository import PinnedMemoryFactRow
from storage.pinned_memory_repository import SqlitePinnedMemoryRepository


def _request(*, canonical_user_id: str | None = "user_123") -> ContextAssemblyRequest:
    task = Task(
        task_id="task_plugin_1",
        task_type=MessageMetaType.REQUEST,
        problem_statement="Use memory plugins.",
    )
    return ContextAssemblyRequest(
        incoming_content=task,
        execution_task_id=task.task_id,
        incoming_header=MessageHeader(),
        incoming_meta=MessageMeta(
            conversation_id="conversation_plugin_1",
            gateway_context=GatewayContext(canonical_user_id=canonical_user_id),
        ),
        identity_meta=MessageMeta(
            conversation_id="conversation_plugin_1",
            gateway_context=GatewayContext(canonical_user_id=canonical_user_id),
        ),
        incoming_message_json="{}",
    )


def _row(*, bank: str, team_id: str = "", canonical_user_id: str = "", memory_id: int = 1, text: str = "Pinned fact") -> PinnedMemoryFactRow:
    return PinnedMemoryFactRow(
        bank=bank,
        team_id=team_id,
        canonical_user_id=canonical_user_id,
        memory_id=memory_id,
        fact_uuid=f"fact_{memory_id}",
        fact_text=text,
        valid_from_utc="2026-01-01T00:00:00+00:00",
        invalid_after_utc=None,
        tags_json='["tag"]',
        metadata_json='{"source":"test"}',
        source_conversation_id=None,
        source_task_id=None,
        source_turn_index=None,
        source_gateway_session_key=None,
        source_channel_name=None,
        source_chat_id=None,
        source_thread_id=None,
        created_by_kind="test",
        created_by_id=None,
        created_by_display_name=None,
        created_at_utc="2026-01-01T00:00:00+00:00",
        updated_at_utc="2026-01-01T00:00:00+00:00",
    )


class _PinnedRepo:
    def list_coremem(self, *, team_id: str, now_utc: str | None = None, sort: str = "memory_id"):
        assert team_id == "team_test"
        return [_row(bank="coremem", team_id=team_id, text="Team fact")]

    def list_usermem(self, *, canonical_user_id: str, now_utc: str | None = None, sort: str = "memory_id"):
        assert canonical_user_id == "user_123"
        return [_row(bank="usermem", canonical_user_id=canonical_user_id, text="User fact")]


def test_unknown_memory_plugin_id_fails_config_validation() -> None:
    with pytest.raises(ValueError, match="Unknown memory plugin"):
        normalize_memory_config({"plugins": {"order": ["coremem", "not_a_plugin"]}})


def test_memory_plugin_manager_prunes_expired_pinned_memory(tmp_path: Path) -> None:
    repository = SqlitePinnedMemoryRepository(str(tmp_path / "memory.db"))
    repository.create_coremem(
        team_id="team_test",
        fact_text="Expired team fact",
        capacity=5,
        invalid_after_utc="2026-01-01T00:00:00+00:00",
    )
    manager = MemoryPluginManager(
        agent_id="agent_1",
        team_id="team_test",
        named_agent_type="TeamArchitect",
        verified_person_of=lambda _meta: None,
        pinned_memory_repository=repository,
        hydration_plugins=[],
    )

    results = manager.prune("2026-06-10T00:00:00+00:00")

    assert any(result.plugin_id == "pinned_memory_pruner" and result.pruned_count == 1 for result in results)
    assert repository.list_coremem(team_id="team_test") == []
