"""Refresh persisted scheduled-worker definition records and send release-change notices (DP4)."""

from __future__ import annotations

import logging
from typing import Any

from custom_messages.contracts.schedule_worker_v1 import (
    ReleaseDefinitionChangeV1,
    ScheduleWorkerBindingV1,
    WorkerDefinitionRecordV1,
)
from runtime_settings.schedule_definition_rules import (
    _release_change,
    build_definition_record,
    definition_is_current,
)

_logger = logging.getLogger(__name__)


def refresh_definition_record(
    agent: Any, binding: ScheduleWorkerBindingV1
) -> WorkerDefinitionRecordV1 | None:
    """Record what a deploy changed for a schedule whose definition is current.

    Runs on the lead's reconciliation pass. A paused (changed) team definition
    keeps its saved record so the reviewer sees what was approved. The binding
    and its revision are never touched here.
    """
    records = agent.stores.schedule_store.worker_records
    definition = agent.protocol1.local_team_runtime.resolve_definition(binding.target_agent_type)
    stored: WorkerDefinitionRecordV1 | None = records.get_definition_record(
        binding.schedule_id, binding.team_id
    )
    if definition is None or not definition_is_current(binding, definition):
        return stored
    current = build_definition_record(
        definition,
        schedule_id=binding.schedule_id,
        team_id=binding.team_id,
        policy_revision=binding.revision,
    )
    if stored is None:
        if records.save_definition_record(current):
            _logger.info(
                "Recorded scheduled worker definition. "
                "event=schedule_worker_definition_recorded schedule_id=%s agent_type=%s source=%s",
                binding.schedule_id,
                binding.target_agent_type,
                current.source,
            )
        return current
    if stored.launch_digest == current.launch_digest:
        return stored
    change = _release_change(stored, current)
    refreshed = current.model_copy(update={"last_release_change": change})
    if records.save_definition_record(refreshed):
        _logger.info(
            "Scheduled worker definition changed with the running code; the schedule "
            "keeps running. event=schedule_worker_definition_refreshed schedule_id=%s "
            "agent_type=%s source=%s tools_added=%s tools_removed=%s prompt_changed=%s "
            "declaration_changed=%s",
            binding.schedule_id,
            binding.target_agent_type,
            current.source,
            list(change.tools_added),
            list(change.tools_removed),
            change.prompt_changed,
            change.declaration_changed,
        )
        _notice_release_change(agent, binding, change)
    return refreshed


def _notice_release_change(agent: Any, binding: ScheduleWorkerBindingV1, change: ReleaseDefinitionChangeV1) -> None:
    """Tell the schedule's owner what a release changed in its worker (the schedule keeps running)."""

    from custom_agents.access_runtime import send_access_notice
    from custom_messages.contracts.access_v2 import AccessNoticeKind

    parts = []
    if change.tools_added:
        parts.append("tools added: " + ", ".join(change.tools_added))
    if change.tools_removed:
        parts.append("tools removed: " + ", ".join(change.tools_removed))
    if change.prompt_changed:
        parts.append("its instructions changed")
    if change.declaration_changed:
        parts.append("its declared settings changed")
    send_access_notice(
        agent,
        kind=AccessNoticeKind.RELEASE_CHANGED,
        title=f"An update changed {binding.target_agent_type}, which runs one of your schedules",
        summary=(
            f"The installed update changed {binding.target_agent_type} ("
            + ("; ".join(parts) or "details in the schedule's history")
            + f"). Schedule {binding.schedule_id} keeps running with its existing access."
        ),
        person_id=binding.owner_canonical_user_id,
    )
