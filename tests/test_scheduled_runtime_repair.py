from custom_agents.task_operation_runtime import TaskOperationRuntime
import logging
from types import SimpleNamespace

import pytest

from custom_agents.conversation_store import ConversationStore
from custom_agents.schedule_store import ScheduleStore
from custom_messages.contracts.routing_v1 import (
    GatewayContext,
    MessageHeader,
    MessageMeta,
)
from custom_messages.contracts.schedule_v1 import ScheduledMessage
from custom_messages.contracts.task_v1 import Task
from custom_messages.enums import (
    MessageMetaType,
    ScheduleManagementClass,
    SystemScheduleKind,
)


@pytest.mark.asyncio
async def test_provider_retry_cannot_be_claimed_by_sibling_worker(tmp_path):
    from datetime import datetime, timedelta, timezone
    from custom_agents.strands_agent import UniversalAgent

    agent = _FakeAgent()
    agent.named_agent_type = "WebResearchAgent"
    agent.instance_timezone = "UTC"
    agent._schedule_store = ScheduleStore(db_path=str(tmp_path / "timers.db"))
    agent._ensure_schedule_store = lambda: agent._schedule_store
    info = SimpleNamespace(
        task=Task(task_id="paused_task", task_type=MessageMetaType.REQUEST),
        header=MessageHeader(from_agent_id="requester"),
        meta=MessageMeta(),
    )
    schedule = await UniversalAgent._schedule_provider_cooldown_retry(
        agent, task_info=info, retry_at=datetime.now(timezone.utc) - timedelta(seconds=1)
    )
    assert agent._schedule_store.claim_next_due(
        claimer_agent_id="sibling_worker", claimer_named_agent_type=agent.named_agent_type,
        claimer_team_id=agent.team_id,
    ) is None
    claimed = agent._schedule_store.claim_next_due(
        claimer_agent_id=agent.id, claimer_named_agent_type=agent.named_agent_type,
        claimer_team_id=agent.team_id,
    )
    assert claimed is not None and claimed["schedule_id"] == schedule.schedule_id


@pytest.mark.parametrize("management,kind", [
    (ScheduleManagementClass.USER, None),
    (ScheduleManagementClass.SYSTEM, SystemScheduleKind.UNCLASSIFIED),
])
def test_heartbeat_name_does_not_grant_launcher_behavior(management, kind):
    from custom_agents.heartbeat_store import is_heartbeat_launcher

    schedule = ScheduledMessage(
        schedule_name="heartbeat:personal", management_class=management, system_schedule_kind=kind,
        payload=Task(task_type=MessageMetaType.REQUEST),
        payload_meta=MessageMeta(gateway_context=GatewayContext(heartbeat_source_id="source")),
        interval_ms=60_000,
    )
    assert not is_heartbeat_launcher(schedule)


class _FakeScheduleStore:
    def __init__(self):
        self.added = None

    def add(self, schedule, **kwargs):
        self.added = schedule
        self.kwargs = kwargs

    def get_scheduled_message(self, schedule_id):
        return None


class _FakeSchedulerWake:
    def __init__(self):
        self.was_set = False

    def set(self):
        self.was_set = True


class _FakeAgent:
    id = "agent_1"
    name = "manager"
    team_id = "team_1"
    named_agent_type = "TeamArchitect"

    def __init__(self, tmp_path=None):
        self.task_manager = SimpleNamespace(operations_runtime=TaskOperationRuntime())
        self._logger = logging.getLogger("test_scheduled_runtime_repair")
        self._schedule_store = _FakeScheduleStore()
        self._scheduler_wake = _FakeSchedulerWake()
        self._conversation_store = (
            ConversationStore(db_path=str(tmp_path / "conversation.db"), artifacts_dir=tmp_path / "conversation_artifacts")
            if tmp_path
            else None
        )
        self.records = []

    async def _record_runtime_repair_anomaly(self, event, summary, **kwargs):
        self.records.append((event, summary, kwargs))
