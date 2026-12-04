from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path
from types import SimpleNamespace

import pytest

from assistant_gateway.config import GatewayInstanceConfig
from custom_agents.conversation_store import ConversationStore
from custom_agents.manager_bootstrap_runtime import run_manager_bootstrap
from custom_agents.schedule_store import ScheduleStore
from custom_agents.task_operation_runtime import TaskOperationRuntime
from custom_messages.contracts.access_v2 import PersonStanding
from custom_messages.contracts.envelope_v1 import MessageEnvelope
from custom_messages.contracts.routing_v1 import (
    PERSON_GATEWAY_FIELDS,
    GatewayContext,
    MessageMeta,
)
from custom_messages.contracts.schedule_v1 import ScheduledMessage
from custom_messages.contracts.task_v1 import Task
from custom_messages.enums import MessageMetaType
from custom_tools.schedule_inspection import ScheduleView, list_schedule_payloads
from storage.pinned_memory_repository import create_pinned_memory_repository
from storage.sqlite_connection import connect_sqlite
from storage.task_archive_repository import SqliteTaskArchiveRepository
from tests import scheduled_run_support as scheduled_runs
from tests.broker_access_support import (
    forget_task_context_keys,
    signed_task_context,
    use_broker_authority_verifier,
)


@pytest.fixture(autouse=True)
def _gateway_signing_keys(monkeypatch: pytest.MonkeyPatch):
    """Gateway commands name their person only through a gateway-signed authority token."""

    forget_task_context_keys()
    use_broker_authority_verifier()
    yield
    forget_task_context_keys()


def _signed(context: GatewayContext, *, team_id: str, roles: list[str]) -> GatewayContext:
    """The gateway context with the signed-in person signed, as the gateway sends it."""

    signed = signed_task_context(
        context.canonical_user_id, team_id=team_id, roles=tuple(roles)
    )
    return context.model_copy(update={"task_context": signed})


class _CaptureComms:
    def __init__(self) -> None:
        self.messages: list[MessageEnvelope] = []

    async def send_message(self, *, message: MessageEnvelope, routing_key: str) -> None:
        self.messages.append(message)


def _config(tmp_path: Path) -> GatewayInstanceConfig:
    config = GatewayInstanceConfig.create(
        instance_name="manager_control",
        instance_root=str(tmp_path / "instance"),
        team_id="team_control",
        timezone="America/Chicago",
        display_name="Owner",
        initial_user_context="Prefers concise status updates.",
    )
    config.state.storage.sqlite.path = str(tmp_path / "manager.db")
    config.layout.ensure_directories()
    return config


def _bootstrap_agent(config: GatewayInstanceConfig) -> SimpleNamespace:
    repository = create_pinned_memory_repository(config.manager_storage_settings)
    return SimpleNamespace(
        id="manager_1",
        name="Manager",
        is_team_lead=True,
        team_id=config.gateway.team_id,
        instance_root=str(config.instance_root_path),
        workspace_dir=str(config.workspace_path),
        layout=config.layout,
        memory_config=dict(config.agent.memory or {}),
        task_manager=SimpleNamespace(
            operations_runtime=TaskOperationRuntime(),
            storage_settings=config.manager_storage_settings,
            _db_path=config.manager_storage_settings.sqlite_path or "",
        ),
        _pinned_memory_repository=repository,
        _logger=logging.getLogger("test.manager_bootstrap"),
        bootstrap_config={
            "instance_name": config.instance_name,
            "instance_root": str(config.instance_root_path),
            "workspace_dir": str(config.workspace_path),
            "team_id": config.gateway.team_id,
            "canonical_user_id": config.user.canonical_user_id,
            "timezone": config.user.timezone,
            "initial_user_context": config.user.initial_context,
            "heartbeat_enabled": False,
            "heartbeat_source_id": "hb_source_test",
        },
    )


@pytest.mark.parametrize("embedded_owner", [None, "usr_stale_person"])
def test_manager_bootstrap_imports_legacy_files_once_and_gives_away_no_records(
    tmp_path: Path,
    embedded_owner: str | None,
) -> None:
    """Records with no owner are work for no person; no start makes them the first user's."""

    config = _config(tmp_path)
    # The layout move commands put the old single workspace's files in team/.
    legacy_dir = config.layout.team_dir
    (legacy_dir / "USER.md").write_text(
        "Legacy user profile.\n", encoding="utf-8"
    )
    (legacy_dir / "HEARTBEAT.md").write_text(
        "# Heartbeat\n\n## Active Tasks\n\n- Check the inbox.\n",
        encoding="utf-8",
    )
    store = ScheduleStore(storage_settings=config.manager_storage_settings)
    store.add(
        ScheduledMessage(
            schedule_id="legacy_schedule",
            payload=Task(
                task_type=MessageMetaType.REQUEST, problem_statement="Legacy task"
            ),
            payload_meta=MessageMeta(
                gateway_context=GatewayContext(
                    session_key="legacy_session", canonical_user_id=embedded_owner
                )
            ),
            interval_ms=60_000,
            repeat_count=None,
        )
    )
    # Adding the nullable owner column to an old row leaves it unassigned,
    # even when its saved JSON still names the former single user's person.
    with connect_sqlite(config.manager_storage_settings.sqlite_path or "") as conn:
        conn.execute(
            "UPDATE scheduled_messages SET owner_canonical_user_id = NULL WHERE schedule_id = 'legacy_schedule'"
        )
    # A finished run for no person, such as the knowledge curator's team run.
    SqliteTaskArchiveRepository(config.manager_storage_settings.sqlite_path or "").save_completed_task(
        archive_id="archive_system_run",
        task_id="task_system_run",
        owner_agent_id="manager_1",
        owner_agent_name="Manager",
        team_id=config.gateway.team_id,
        task_json="{}",
        status="completed",
    )
    agent = _bootstrap_agent(config)

    first = run_manager_bootstrap(agent)
    second = run_manager_bootstrap(agent)

    rows = create_pinned_memory_repository(
        config.manager_storage_settings
    ).list_usermem(canonical_user_id=config.user.canonical_user_id)
    assert first.onboarding_memory_id is not None
    assert "migrated" in {result.status for result in first.workspace_migrations}
    assert {result.status for result in second.workspace_migrations} == {"not_present"}
    assert {row.fact_text for row in rows} == {
        "Prefers concise status updates.",
        "Legacy user profile.",
    }
    restored = store.get_scheduled_message("legacy_schedule")
    assert restored is not None
    assert restored.payload_meta.gateway_context.canonical_user_id is None
    with connect_sqlite(config.manager_storage_settings.sqlite_path or "") as conn:
        owners = conn.execute(
            "SELECT owner_canonical_user_id FROM completed_tasks WHERE task_id = 'task_system_run' "
            "UNION ALL SELECT owner_canonical_user_id FROM scheduled_messages WHERE schedule_id = 'legacy_schedule'"
        ).fetchall()
    assert [row[0] for row in owners] == [None, None]
    assert not (legacy_dir / "USER.md").exists()
    assert not (legacy_dir / "HEARTBEAT.md").exists()


@pytest.mark.parametrize("embedded_owner", [None, scheduled_runs.ANN])
def test_legacy_ownerless_schedule_stays_unassigned_through_startup_and_firing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, embedded_owner: str | None
) -> None:
    """A nullable column upgrade must not turn saved personal identity into a run owner."""

    world = scheduled_runs.build_world(tmp_path, monkeypatch)
    scheduled_runs.record_ann(world, PersonStanding.ACTIVE)
    schedule = scheduled_runs.save_schedule(world)
    schedule.payload_meta.conversation_id = "old_personal_conversation"
    schedule.payload_meta.followup_to_task_id = "old_personal_task"
    context = schedule.payload_meta.gateway_context
    context.canonical_user_id = embedded_owner
    context.delivery_ref = "dr_old_personal_session"
    context.scheduled_job_id = schedule.schedule_id
    world.store.add(schedule)
    raw_json = schedule.model_dump_json()
    # Reproduce the real schema upgrade: old JSON has identity, but there was
    # no owner column. Initializing the repository adds it without an owner.
    with connect_sqlite(world.db_path) as conn:
        conn.execute("DROP INDEX idx_scheduled_messages_owner_user")
        conn.execute("ALTER TABLE scheduled_messages DROP COLUMN owner_canonical_user_id")
    world.store = ScheduleStore(storage_settings=world.tasks.storage_settings)
    world.scheduler._store = world.store
    world.manager._schedule_store = world.store
    world.worker._schedule_store = world.store
    world.worker._conversation_store = ConversationStore(
        world.db_path, artifacts_dir=tmp_path / "conversation_artifacts"
    )
    bootstrap = _bootstrap_agent(_config(tmp_path))
    run_manager_bootstrap(bootstrap)
    run_manager_bootstrap(bootstrap)

    loaded = world.store.get_scheduled_message(schedule.schedule_id)
    assert loaded is not None
    assert all(getattr(loaded.payload_meta.gateway_context, name) is None for name in PERSON_GATEWAY_FIELDS)
    assert loaded.payload_meta.conversation_id is None
    assert loaded.payload_meta.followup_to_task_id is None
    assert loaded.payload_meta.gateway_context.scheduled_job_id == schedule.schedule_id
    assert loaded.payload_header.to_routing_path == schedule.payload_header.to_routing_path
    assert list_schedule_payloads(world.store, view=ScheduleView(owner=scheduled_runs.ANN)) == []
    with connect_sqlite(world.db_path) as conn:
        row = conn.execute(
            "SELECT owner_canonical_user_id, schedule_json FROM scheduled_messages WHERE schedule_id = ?",
            (schedule.schedule_id,),
        ).fetchone()
    assert row[0] is None
    assert json.loads(row[1]) == json.loads(raw_json), "Loading changes no stored record."

    async def scenario():
        await scheduled_runs.subscribe(world)
        return await scheduled_runs.fire(world, scheduled_runs.claim(world))

    assert asyncio.run(scenario()) == {}, "The ownerless occurrence commits without a scope mismatch."
    run = scheduled_runs.queued_run(world)
    assert run.owner_person_id is None
    signed = scheduled_runs.run_context(run, world)
    assert signed.person_id is None and signed.person_roles == ()
    assert all(
        getattr(run.meta.gateway_context, name) is None
        for name in PERSON_GATEWAY_FIELDS
        if name != "task_context"
    )
    assert scheduled_runs.claim_row(world) == (None, None)
    conversations = world.worker._conversation_store
    assert conversations.get_turn_by_task_id(run.task.task_id)["owner_canonical_user_id"] is None
    assert conversations.list_conversations(owner_canonical_user_id=scheduled_runs.ANN) == []


def test_gateway_runtime_has_no_manager_repository_imports() -> None:
    gateway_root = Path(__file__).parents[1] / "assistant_gateway"
    gateway_sources = {
        path.relative_to(gateway_root): path.read_text(encoding="utf-8")
        for path in gateway_root.rglob("*.py")
    }
    forbidden = (
        "custom_agents.conversation_store",
        "custom_agents.heartbeat_store",
        "custom_agents.schedule_store",
        "storage.pinned_memory_repository",
        "storage.runtime_state_repository",
        "storage.task_archive_repository",
        "storage.conversation_repository",
        "storage.plan_repository",
    )
    violations = {
        str(path): module
        for path, source in gateway_sources.items()
        for module in forbidden
        if module in source
    }
    assert violations == {}
