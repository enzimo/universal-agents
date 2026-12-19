"""The ``schedules`` transfer section: schedules, their sessions and targets, the heartbeat list and worker setup.

One real old instance with SQLite stores is exported with the real sections
and imported into a fresh root; everything is read back through the new
instance's stores.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from custom_agents.heartbeat_store import HeartbeatStore
from custom_agents.local_schedule_policy import local_schedule_service_id
from access_control.schedule_execution_identity import execution_digest
from storage.schedule_permits import (
    ScheduleMutationAuthorityMode,
    build_schedule_mutation_permit,
    schedule_control_state_digest,
)
from custom_agents.schedule_store import ScheduleStore
from custom_messages.contracts.routing_v1 import GatewayContext, MessageMeta
from custom_messages.contracts.schedule_v1 import (
    ScheduledMessage,
    ScheduleMemoryLedger,
    ScheduleMemoryPolicy,
    ScheduleTaskMemory,
)
from custom_messages.contracts.schedule_worker_v1 import ScheduleWorkerBindingV1, ScheduleWorkerPolicySpecV1
from custom_messages.contracts.task_v1 import Task
from custom_messages.enums import MessageMetaType, ScheduleManagementClass, SystemScheduleKind
from custom_transport.protocol1.delivery_refs import DeliveryRefs, ensure_delivery_ref_key
from ua_kernel.removed_env_vars import REMOVED_SIGNING_KEY_ENV_VARS
from custom_messages.contracts.execution_v1 import (
    AutomationJobV2,
    AutomationScheduleKind,
    AutomationScheduleV1,
    OwnerScopeKind,
    OwnerScopeV1,
)
from storage.execution_control_repository import create_execution_control_repository
from storage.gateway_state_repository import create_gateway_state_repository
from storage.worker_pool_repository import WorkerPoolRepository
from ua_kernel.transfer.container import TransferReader
from ua_kernel.transfer.crypto import new_key_derivation
from team_transfer.people import PeopleSection
from team_transfer.schedules import SchedulesSection
from team_transfer.sections import RecordOutcome
from team_transfer.service import export_source, export_team, import_team
from team_transfer.settings import SettingsSection
from tests.pinned_memory_support import new_instance

PASSPHRASE = "correct horse battery staple"
FAST_KEYS = {"opslimit": 1, "memlimit": 8192}
SECTIONS = (SettingsSection(), PeopleSection(), SchedulesSection())
TEAM = "team_a"
LEAD = "TeamArchitect"
WORKER = "WebResearchAgent"
FAR_FUTURE = "2099-01-01T00:00:00+00:00"
LONG_AGO = "2020-01-01T00:00:00+00:00"
TELEGRAM = {"channel_name": "telegram", "user_id": "tg-42", "chat_id": "42"}


def _schedule(schedule_id: str, owner: str | None, *, delivery_ref: str | None = None, **fields: Any) -> ScheduledMessage:
    context = GatewayContext(
        gateway_instance_name="alpha",
        canonical_user_id=owner,
        delivery_ref=delivery_ref,
        delivery_mode="proactive",
    )
    values: dict[str, Any] = {
        "schedule_id": schedule_id,
        "schedule_name": schedule_id,
        "management_class": ScheduleManagementClass.USER,
        "payload": Task(task_type=MessageMetaType.REQUEST, problem_statement=f"Run {schedule_id}"),
        "payload_meta": MessageMeta(gateway_context=context),
        "claim_team_id": TEAM,
        "claim_named_agent_type": LEAD,
        "interval_ms": 3_600_000,
        "repeat_count": None,
        "next_fire_at": LONG_AGO,
    }
    values.update(fields)
    return ScheduledMessage(**values)


def _system(schedule_id: str, kind: SystemScheduleKind, owner: str = "usr_ana", **fields: Any) -> ScheduledMessage:
    return _schedule(schedule_id, owner, management_class=ScheduleManagementClass.SYSTEM, system_schedule_kind=kind, **fields)


def _people(config: Any) -> Any:
    repository = create_gateway_state_repository(config.state_storage_settings)
    for person, role, status in (("usr_ana", "owner", "active"), ("usr_ben", "member", "active"), ("usr_gone", "member", "removed")):
        repository.create_gateway_user(canonical_user_id=person, display_name=person, timezone="UTC")
        repository.create_team_membership(canonical_user_id=person, team_id=TEAM, role=role, status=status)
    return repository


def _sessions(repository: Any) -> None:
    for key, owner, alias in (("sess_ana", "usr_ana", "garden"), ("sess_ana_other", "usr_ana", None), ("sess_gone", "usr_gone", None)):
        repository.upsert_session(
            session_key=key, session_alias=alias, conversation_id=f"conv_{key}", last_task_id=f"task_{key}",
            manager_agent_id="mgr_old", status="active", owner_canonical_user_id=owner, **TELEGRAM,
        )
    repository.set_active_session_for_channel(session_key="sess_ana", **TELEGRAM)
    repository.upsert_scheduled_target(
        scheduled_job_id="sched_daily", session_key="sess_ana", conversation_id="conv_sched", owner_canonical_user_id="usr_ana"
    )
    repository.upsert_scheduled_target(
        scheduled_job_id="sched_gone", session_key="sess_gone", conversation_id="conv_gone", owner_canonical_user_id="usr_gone"
    )


def _schedules(store: ScheduleStore, heartbeat_source: str) -> None:
    daily = _schedule(
        "sched_daily", "usr_ana",
        schedule_memory=ScheduleTaskMemory(policy=ScheduleMemoryPolicy(notify="always"), ledger=ScheduleMemoryLedger(total_runs=5)),
    )
    launcher = _system("heartbeat_launcher", SystemScheduleKind.HEARTBEAT_LAUNCHER, schedule_name="heartbeat:alpha")
    launcher.payload_meta.gateway_context.heartbeat_source_id = heartbeat_source
    for schedule, vouched in (
        (daily, True),
        (_schedule("sched_paused", "usr_ana", interval_ms=None, cron_expression="0 9 * * *",
                   cron_timezone="Europe/Lisbon", paused_until=FAR_FUTURE, next_fire_at=None), True),
        (_schedule("sched_once_past", "usr_ana", interval_ms=None, repeat_count=1), True),
        (_schedule("sched_once_future", "usr_ana", interval_ms=None, repeat_count=1, next_fire_at=FAR_FUTURE), True),
        (_schedule("sched_gone", "usr_gone"), True),
        (_schedule("sched_unvouched", "usr_ana"), False),
        (_schedule("sched_worker", "usr_ana", claim_named_agent_type=WORKER), True),
        (launcher, False),
        (_system("sched_aar", SystemScheduleKind.AFTER_ACTION_REPORT_REVIEW, interval_ms=None, repeat_count=1, next_fire_at=FAR_FUTURE), False),
        (_system("mem_rev_core", SystemScheduleKind.MEMORY_REVIEW_COREMEM, enabled=False), False),
        (_system("sched_sys_worker", SystemScheduleKind.MEMORY_REVIEW_USERMEM, claim_named_agent_type=WORKER), False),
    ):
        store.add(schedule, owner_vouched=vouched)


def _binding(store: ScheduleStore, schedule_id: str, **fields: Any) -> None:
    stored = store.get_scheduled_message(schedule_id)
    binding = ScheduleWorkerBindingV1(
        schedule_id=schedule_id, team_id=TEAM, owner_canonical_user_id="usr_ana", target_agent_type=WORKER,
        definition_digest="d" * 64, execution_digest=execution_digest(stored, "d" * 64), revision=1,
        policy=ScheduleWorkerPolicySpecV1(), **{"actor_principal_id": "lead", "authority_mode": "agreement", **fields},
    )
    permit = build_schedule_mutation_permit(
        schedule=stored, operation="update", authority_mode=ScheduleMutationAuthorityMode.TRUSTED_RUNTIME,
        actor_principal_id="runtime", owner_canonical_user_id="usr_ana", team_id=TEAM, candidate=stored,
    )
    store.worker_records.configure(
        binding, stored, expected_revision=0, expected_control_digest=schedule_control_state_digest(stored),
        system_mutation_permit=permit,
    )


def _workers_and_pools(config: Any, store: ScheduleStore) -> None:
    # Set up by the runtime itself, as install_schedule_default does for a person's schedule nobody set up.
    _binding(
        store, "sched_worker", blocked_reason="agent_definition_changed",
        actor_principal_id=local_schedule_service_id(TEAM), authority_mode="runtime_default",
    )
    _binding(store, "sched_sys_worker")
    pools = WorkerPoolRepository(config.manager_storage_settings)
    later = datetime.now(timezone.utc) + timedelta(days=2)
    for scope, size, until in (
        ("*", 4, None),
        (WORKER, 2, None),
        (WORKER, 5, later),
        ("GhostAgent", 1, None),
        ("PersonalAdminAgent", 3, datetime.now(timezone.utc) - timedelta(days=1)),
    ):
        pools.set_limit(team_id=TEAM, scope=scope, max_workers=size, until_utc=until, set_by="TeamArchitect", reason="load")


def _heartbeat_and_execution(config: Any) -> None:
    heartbeat = HeartbeatStore(storage_settings=config.manager_storage_settings)
    source = config.heartbeat.source_id
    heartbeat.upsert_source(source_id=source, title="Heartbeat", enabled=True)
    heartbeat.add_item(source_id=source, title="Water", instruction="Water the plants.", conversation_id="conv_hb",
                       heartbeat_item_id="hb_water", source_key="key_water")
    heartbeat.add_item(source_id=source, title="Goal", instruction="Advance the goal.", conversation_id="conv_hb2",
                       heartbeat_item_id="hb_goal", objective_id="obj_missing")
    owner = OwnerScopeV1(scope_kind=OwnerScopeKind.TEAM, owner_id=TEAM, team_id=TEAM)
    create_execution_control_repository(config.manager_storage_settings).create_job(
        AutomationJobV2(
            job_id="exec_job_1", name="Nightly export", owner=owner, revision_id="exec_rev_1", revision_digest="e" * 64,
            schedule=AutomationScheduleV1(schedule_kind=AutomationScheduleKind.INTERVAL, interval_seconds=3600),
        )
    )


def _old_instance(tmp_path: Path) -> tuple[Path, ScheduleStore]:
    path, config = new_instance(tmp_path, "alpha", TEAM)
    _sessions(_people(config))
    store = ScheduleStore(storage_settings=config.manager_storage_settings, default_cron_timezone="UTC")
    _schedules(store, config.heartbeat.source_id)
    _workers_and_pools(config, store)
    _heartbeat_and_execution(config)
    return path, store


def _transfer(tmp_path: Path, config_path: Path) -> tuple[Any, Any]:
    from runtime_settings.instance_config import GatewayInstanceConfig

    out = tmp_path / "team.uatransfer"
    export_team(
        export_source(config_path), out, PASSPHRASE, owner_person_id="usr_ana", sections=SECTIONS,
        key_derivation=new_key_derivation(**FAST_KEYS),
    )
    with TransferReader.open(out, PASSPHRASE) as reader:
        plan = import_team(reader, tmp_path / "new", dry_run=False, sections=SECTIONS)
    return plan, GatewayInstanceConfig.load(tmp_path / "new" / "instance_config.yaml")


@pytest.fixture
def moved(tmp_path: Path) -> tuple[dict[str, Any], Any, ScheduleStore, ScheduleStore]:
    config_path, old_store = _old_instance(tmp_path)
    plan, config = _transfer(tmp_path, config_path)
    outcomes = {r.key: r for r in plan.records if r.section == "schedules"}
    new_store = ScheduleStore(storage_settings=config.manager_storage_settings, default_cron_timezone="UTC")
    return outcomes, config, old_store, new_store


def _outcome(outcomes: dict[str, Any], key: str) -> RecordOutcome:
    return outcomes[key].outcome


def test_transfer_keeps_zero_remaining_runs_so_an_exhausted_job_cannot_replay(tmp_path: Path) -> None:
    config_path, source = _old_instance(tmp_path)
    schedule = source.get_scheduled_message("sched_once_future")
    source.add(schedule, remaining_count_override=0)
    _plan, config = _transfer(tmp_path, config_path)
    destination = ScheduleStore(storage_settings=config.manager_storage_settings)
    row = destination.get_row("sched_once_future")
    assert row is not None and row["remaining_count"] == 0, "it arrives as it left: finishing"
    # Its run did not move, so nothing keeps it: cleanup removes it instead of running it again.
    assert destination.prune_expired() == 1
    assert destination.get_scheduled_message("sched_once_future") is None


def test_a_persons_recurring_schedule_carries_owner_vouched_without_signing_keys(moved: Any) -> None:
    outcomes, config, _old_store, new_store = moved
    assert _outcome(outcomes, "schedule/sched_daily") is RecordOutcome.IMPORT
    schedule = new_store.get_scheduled_message("sched_daily")
    assert schedule.enabled
    next_run = datetime.fromisoformat(schedule.next_fire_at)
    assert datetime.now(timezone.utc) < next_run <= datetime.now(timezone.utc) + timedelta(hours=1), "computed from now"
    assert schedule.schedule_memory.policy.notify == "always" and schedule.schedule_memory.ledger.total_runs == 0

    # No legacy signing keys are read on export or written on import (A7).
    env_text = config.layout.team_env_path.read_text(encoding="utf-8")
    for removed in REMOVED_SIGNING_KEY_ENV_VARS:
        assert removed not in env_text
    assert new_store.is_owner_vouched("sched_daily") is True
    assert schedule.payload_meta.gateway_context.task_context is None
    assert new_store.is_owner_vouched("sched_unvouched") is False


def test_agent_installed_member_recurring_schedule_carries_chat_target_via_delivery_ref(tmp_path: Path) -> None:
    """C31: an agent-made recurring schedule for a member that has never run yet has only a
    delivery_ref (no gateway_scheduled_targets row and no gateway_context.session_key). Export
    resolves it with the source DeliveryRefs key into a scheduled_target + session, and import
    writes the target and recomputes the destination delivery_ref so replies and chat listing work."""

    path, old_config = new_instance(tmp_path / "old", "alpha", TEAM)
    ensure_delivery_ref_key(old_config.layout)
    old_refs = DeliveryRefs.load(old_config.layout, TEAM)
    repo = _people(old_config)
    repo.upsert_session(
        session_key="sess_ben_dm",
        session_alias="ben-chat",
        conversation_id="conv_ben_dm",
        last_task_id="task_ben_1",
        manager_agent_id="mgr_old",
        status="active",
        owner_canonical_user_id="usr_ben",
        channel_name="telegram",
        user_id="tg-99",
        chat_id="99",
    )
    old_ref = old_refs.ref("sess_ben_dm")
    old_store = ScheduleStore(storage_settings=old_config.manager_storage_settings, default_cron_timezone="UTC")
    # Agent-made recurring schedule: no session_key in GatewayContext, dedicated conversation_id,
    # no gateway_scheduled_targets row yet — only delivery_ref + owner_vouched=True.
    member_sched = _schedule(
        "sched_ben_weekly",
        "usr_ben",
        delivery_ref=old_ref,
        payload_meta=MessageMeta(
            conversation_id="conv_ben_weekly_dedicated",
            gateway_context=GatewayContext(
                gateway_instance_name="alpha",
                canonical_user_id="usr_ben",
                delivery_ref=old_ref,
                delivery_mode="proactive",
            ),
        ),
    )
    old_store.add(member_sched, owner_vouched=True, delivery_ref=old_ref)
    assert repo.get_scheduled_target("sched_ben_weekly") is None

    plan, new_config = _transfer(tmp_path, path)
    outcomes = {r.key: r for r in plan.records if r.section == "schedules"}
    assert outcomes["session/sess_ben_dm"].outcome is RecordOutcome.IMPORT
    assert outcomes["schedule/sched_ben_weekly"].outcome is RecordOutcome.IMPORT
    assert outcomes["scheduled_target/sched_ben_weekly"].outcome is RecordOutcome.IMPORT

    new_repo = create_gateway_state_repository(new_config.state_storage_settings)
    target = new_repo.get_scheduled_target("sched_ben_weekly")
    assert target is not None
    assert (target.session_key, target.conversation_id, target.owner_canonical_user_id) == (
        "sess_ben_dm",
        "conv_ben_weekly_dedicated",
        "usr_ben",
    )
    new_session = new_repo.get_session("sess_ben_dm")
    assert new_session is not None and new_session.owner_canonical_user_id == "usr_ben"

    new_store = ScheduleStore(storage_settings=new_config.manager_storage_settings, default_cron_timezone="UTC")
    assert new_store.is_owner_vouched("sched_ben_weekly") is True
    new_refs = DeliveryRefs.load(new_config.layout, TEAM)
    expected_new_ref = new_refs.ref("sess_ben_dm")
    assert expected_new_ref != old_ref, "destination uses its own delivery-ref key"
    assert new_store.delivery_ref_of("sched_ben_weekly") == expected_new_ref
    imported_sched = new_store.get_scheduled_message("sched_ben_weekly")
    assert imported_sched is not None
    assert imported_sched.payload_meta.gateway_context.delivery_ref == expected_new_ref


def test_c50_v6_schedule_archive_without_scheduled_target_preserves_chat_route_and_delivery_ref(
    tmp_path: Path,
) -> None:
    """C50: importing a v6 schedules section whose schedule carries gateway_context.session_key
    without a separate scheduled_target synthesizes scheduled_target before stripping chat fields,
    populating both gateway_scheduled_targets and ScheduleStore.delivery_ref_of()."""

    import yaml
    from runtime_settings.instance_config import GatewayInstanceConfig
    from team_transfer.schedule_markdown import _BLOCK
    from team_transfer.schedules import SchedulesSection

    class SchedulesAsV6(SchedulesSection):
        schema_version = 6

        def export(self, source: Any, files: Any) -> Any:
            exported = super().export(source, files)
            v6_records = []
            for rec in exported.records:
                if rec.get("kind") == "scheduled_target" and rec.get("record_id") == "sched_daily":
                    # Simulate a pre-v7 archive that carried session_key only inside schedule YAML.
                    continue
                if rec.get("kind") == "schedule" and rec.get("record_id") == "sched_daily":
                    md = rec["schedule"]["markdown"]
                    match = _BLOCK.search(md)
                    assert match is not None
                    parsed = yaml.safe_load(match.group(1))
                    parsed["payload_meta"]["conversation_id"] = "conv_v6_legacy"
                    gw = parsed["payload_meta"]["gateway_context"]
                    gw["session_key"] = "sess_ana"
                    gw["channel_name"] = "telegram"
                    gw["user_id"] = "tg-1"
                    gw["chat_id"] = "42"
                    gw["thread_id"] = "7"
                    dumped = yaml.safe_dump(parsed, sort_keys=False, allow_unicode=True)
                    new_md = md[: match.start()] + "```yaml\n" + dumped + "```" + md[match.end() :]
                    rec = {**rec, "schedule": {**rec["schedule"], "markdown": new_md}}
                v6_records.append(rec)
            from dataclasses import replace as _replace_export

            return _replace_export(exported, records=v6_records)

    config_path, _old_store = _old_instance(tmp_path / "old")
    v6_archive = tmp_path / "v6.uatransfer"
    v6_sections = tuple(SchedulesAsV6() if s.name == "schedules" else s for s in SECTIONS)
    export_team(
        export_source(config_path),
        v6_archive,
        PASSPHRASE,
        owner_person_id="usr_ana",
        sections=v6_sections,
        key_derivation=new_key_derivation(**FAST_KEYS),
    )

    with TransferReader.open(v6_archive, PASSPHRASE) as reader:
        plan = import_team(reader, tmp_path / "new", dry_run=False, sections=SECTIONS)

    outcomes = {r.key: r for r in plan.records if r.section == "schedules"}
    assert outcomes["schedule/sched_daily"].outcome is RecordOutcome.IMPORT
    assert outcomes["scheduled_target/sched_daily"].outcome is RecordOutcome.IMPORT

    new_config = GatewayInstanceConfig.load(tmp_path / "new" / "instance_config.yaml")
    new_repo = create_gateway_state_repository(new_config.state_storage_settings)
    target = new_repo.get_scheduled_target("sched_daily")
    assert target is not None
    assert (target.session_key, target.conversation_id, target.owner_canonical_user_id) == (
        "sess_ana",
        "conv_v6_legacy",
        "usr_ana",
    )

    new_store = ScheduleStore(storage_settings=new_config.manager_storage_settings, default_cron_timezone="UTC")
    expected_ref = DeliveryRefs.load(new_config.layout, TEAM).ref("sess_ana")
    assert new_store.delivery_ref_of("sched_daily") == expected_ref
    imported_sched = new_store.get_scheduled_message("sched_daily")
    assert imported_sched is not None
    assert imported_sched.payload_meta.gateway_context.delivery_ref == expected_ref


def test_f20_v7_schedule_archive_with_local_attachment_imports_cleanly_to_v8(
    tmp_path: Path,
) -> None:
    """F20 (DI-5): v3-v7 schedule archives carrying storage_type='local' attachments strip
    legacy non-blob storage_refs during upgrade to v8 and validate cleanly."""

    import hashlib
    import yaml
    from runtime_settings.instance_config import GatewayInstanceConfig
    from team_transfer.schedule_markdown import _BLOCK
    from team_transfer.schedules import SchedulesSection

    digest_hex = hashlib.sha256(b"legacy-schedule-attachment").hexdigest()
    legacy_attachment = {
        "attachment_id": "att_v7_local_1",
        "filename": "notes.pdf",
        "content_type": "application/pdf",
        "kind": "document",
        "size_bytes": 26,
        "sha256": digest_hex,
        "origin": "web_chat",
        "storage_refs": [
            {"storage_type": "local", "path": "/var/lib/ua/old/notes.pdf"},
        ],
    }

    class SchedulesAsV7WithLocalAttachment(SchedulesSection):
        schema_version = 7

        def export(self, source: Any, files: Any) -> Any:
            exported = super().export(source, files)
            v7_records = []
            for rec in exported.records:
                if rec.get("kind") == "schedule" and rec.get("record_id") == "sched_daily":
                    md = rec["schedule"]["markdown"]
                    match = _BLOCK.search(md)
                    assert match is not None
                    parsed = yaml.safe_load(match.group(1))
                    parsed["payload"]["attachments"] = [legacy_attachment]
                    dumped = yaml.safe_dump(parsed, sort_keys=False, allow_unicode=True)
                    new_md = md[: match.start()] + "```yaml\n" + dumped + "```" + md[match.end() :]
                    rec = {**rec, "schedule": {**rec["schedule"], "markdown": new_md}}
                v7_records.append(rec)
            from dataclasses import replace as _replace_export

            return _replace_export(exported, records=v7_records)

    config_path, _old_store = _old_instance(tmp_path / "old_v7")
    v7_archive = tmp_path / "v7_local_att.uatransfer"
    v7_sections = tuple(
        SchedulesAsV7WithLocalAttachment() if s.name == "schedules" else s for s in SECTIONS
    )
    export_team(
        export_source(config_path),
        v7_archive,
        PASSPHRASE,
        owner_person_id="usr_ana",
        sections=v7_sections,
        key_derivation=new_key_derivation(**FAST_KEYS),
    )

    with TransferReader.open(v7_archive, PASSPHRASE) as reader:
        plan = import_team(reader, tmp_path / "new_v8", dry_run=False, sections=SECTIONS)

    outcomes = {r.key: r for r in plan.records if r.section == "schedules"}
    assert outcomes["schedule/sched_daily"].outcome is RecordOutcome.IMPORT

    new_config = GatewayInstanceConfig.load(tmp_path / "new_v8" / "instance_config.yaml")
    new_store = ScheduleStore(storage_settings=new_config.manager_storage_settings, default_cron_timezone="UTC")
    imported_sched = new_store.get_scheduled_message("sched_daily")
    assert imported_sched is not None
    assert len(imported_sched.payload.attachments) == 1
    assert imported_sched.payload.attachments[0].attachment_id == "att_v7_local_1"
    assert imported_sched.payload.attachments[0].storage_refs == []


def test_schedules_v9_export_upgrades_and_imports_to_current_v10(tmp_path: Path) -> None:
    """A2: A schedules v9 export (omitting v10 action_type/fixed_message/decisions_ahead/root_request)
    upgrades cleanly to v10 with action_type defaulting to 'task'."""
    from dataclasses import replace as _replace_export

    import yaml

    from runtime_settings.instance_config import GatewayInstanceConfig
    from team_transfer.schedule_markdown import _BLOCK
    from team_transfer.schedules import SchedulesSection

    class SchedulesAsV9(SchedulesSection):
        schema_version = 9

        def export(self, source: Any, files: Any) -> Any:
            exported = super().export(source, files)
            v9_records = []
            for rec in exported.records:
                if rec.get("kind") == "schedule" and isinstance(rec.get("schedule"), dict):
                    md = rec["schedule"]["markdown"]
                    match = _BLOCK.search(md)
                    assert match is not None
                    parsed = yaml.safe_load(match.group(1))
                    for v10_field in (
                        "action_type",
                        "fixed_message_text",
                        "fixed_message_attachments",
                        "fixed_message_edge_id",
                    ):
                        parsed.pop(v10_field, None)
                    payload_meta = parsed.get("payload_meta")
                    assert isinstance(payload_meta, dict), "expected exported schedule YAML to include payload_meta"
                    for v10_meta_field in (
                        "decisions_ahead",
                        "root_request_blob_ref",
                        "root_request_context_text",
                    ):
                        payload_meta.pop(v10_meta_field, None)
                        assert v10_meta_field not in payload_meta
                    dumped = yaml.safe_dump(parsed, sort_keys=False, allow_unicode=True)
                    new_md = md[: match.start()] + "```yaml\n" + dumped + "```" + md[match.end() :]
                    rec = {**rec, "schedule": {**rec["schedule"], "markdown": new_md}}
                v9_records.append(rec)
            return _replace_export(exported, records=v9_records)

    config_path, _old_store = _old_instance(tmp_path / "old_v9")
    v9_archive = tmp_path / "v9_schedules.uatransfer"
    v9_sections = tuple(SchedulesAsV9() if s.name == "schedules" else s for s in SECTIONS)
    export_team(
        export_source(config_path),
        v9_archive,
        PASSPHRASE,
        owner_person_id="usr_ana",
        sections=v9_sections,
        key_derivation=new_key_derivation(**FAST_KEYS),
    )

    with TransferReader.open(v9_archive, PASSPHRASE) as reader:
        plan = import_team(reader, tmp_path / "new_v10", dry_run=False, sections=SECTIONS)

    outcomes = {r.key: r for r in plan.records if r.section == "schedules"}
    assert outcomes["schedule/sched_daily"].outcome is RecordOutcome.IMPORT

    new_config = GatewayInstanceConfig.load(tmp_path / "new_v10" / "instance_config.yaml")
    new_store = ScheduleStore(storage_settings=new_config.manager_storage_settings, default_cron_timezone="UTC")
    imported_sched = new_store.get_scheduled_message("sched_daily")
    assert imported_sched is not None
    assert imported_sched.action_type == "task"
    assert imported_sched.fixed_message_text is None
    assert imported_sched.fixed_message_attachments is None
    assert imported_sched.fixed_message_edge_id is None
    assert imported_sched.payload_meta.decisions_ahead is None
    assert imported_sched.payload_meta.root_request_blob_ref is None
    assert imported_sched.payload_meta.root_request_context_text is None


def test_schedules_v10_export_upgrades_and_imports_to_current_v11(tmp_path: Path) -> None:
    """A schedules v10 export (before schedule kind defaults existed) imports with no kind defaults."""
    from dataclasses import replace as _replace_export

    from runtime_settings.instance_config import GatewayInstanceConfig
    from team_transfer.schedule_records import ScheduleRecordKind
    from team_transfer.schedules import SchedulesSection

    class SchedulesAsV10(SchedulesSection):
        schema_version = 10

        def export(self, source: Any, files: Any) -> Any:
            exported = super().export(source, files)
            records = [rec for rec in exported.records if rec.get("kind") != ScheduleRecordKind.KIND_DEFAULT]
            return _replace_export(exported, records=records)

    config_path, _old_store = _old_instance(tmp_path / "old_v10")
    v10_archive = tmp_path / "v10_schedules.uatransfer"
    export_team(
        export_source(config_path),
        v10_archive,
        PASSPHRASE,
        owner_person_id="usr_ana",
        sections=tuple(SchedulesAsV10() if s.name == "schedules" else s for s in SECTIONS),
        key_derivation=new_key_derivation(**FAST_KEYS),
    )
    with TransferReader.open(v10_archive, PASSPHRASE) as reader:
        plan = import_team(reader, tmp_path / "new_v11", dry_run=False, sections=SECTIONS)

    outcomes = {r.key: r for r in plan.records if r.section == "schedules"}
    assert outcomes["schedule/sched_daily"].outcome is RecordOutcome.IMPORT
    new_config = GatewayInstanceConfig.load(tmp_path / "new_v11" / "instance_config.yaml")
    new_store = ScheduleStore(storage_settings=new_config.manager_storage_settings, default_cron_timezone="UTC")
    assert new_store.get_scheduled_message("sched_daily") is not None
    assert list(new_store.list_kind_defaults(TEAM)) == []


def test_schedules_v11_export_upgrades_and_imports_to_current_v12(tmp_path: Path) -> None:
    """A schedules v11 (v0.10.0) export written before Task.knowledge_view existed imports unchanged."""
    from dataclasses import replace as _replace_export

    import yaml

    from runtime_settings.instance_config import GatewayInstanceConfig
    from team_transfer.schedule_markdown import _BLOCK
    from team_transfer.schedule_records import ScheduleRecordKind
    from team_transfer.schedules import SchedulesSection

    class SchedulesAsV11(SchedulesSection):
        schema_version = 11

        def export(self, source: Any, files: Any) -> Any:
            exported = super().export(source, files)
            records = []
            for rec in exported.records:
                if rec.get("kind") == ScheduleRecordKind.SCHEDULE.value:
                    entry = dict(rec["schedule"])
                    md = entry["markdown"]
                    match = _BLOCK.search(md)
                    assert match is not None
                    doc = yaml.safe_load(match.group(1))
                    if isinstance(doc.get("payload"), dict):
                        doc["payload"].pop("knowledge_view", None)
                    entry["markdown"] = (
                        md[: match.start()]
                        + "```yaml\n"
                        + yaml.safe_dump(doc, sort_keys=False, allow_unicode=True)
                        + "```"
                        + md[match.end() :]
                    )
                    records.append({**rec, "schedule": entry})
                else:
                    records.append(rec)
            return _replace_export(exported, records=records)

    config_path, _old_store = _old_instance(tmp_path / "old_v11")
    v11_archive = tmp_path / "v11_schedules.uatransfer"
    export_team(
        export_source(config_path),
        v11_archive,
        PASSPHRASE,
        owner_person_id="usr_ana",
        sections=tuple(SchedulesAsV11() if s.name == "schedules" else s for s in SECTIONS),
        key_derivation=new_key_derivation(**FAST_KEYS),
    )
    with TransferReader.open(v11_archive, PASSPHRASE) as reader:
        plan = import_team(reader, tmp_path / "new_v12", dry_run=False, sections=SECTIONS)

    outcomes = {r.key: r for r in plan.records if r.section == "schedules"}
    assert outcomes["schedule/sched_daily"].outcome is RecordOutcome.IMPORT
    new_config = GatewayInstanceConfig.load(tmp_path / "new_v12" / "instance_config.yaml")
    new_store = ScheduleStore(storage_settings=new_config.manager_storage_settings, default_cron_timezone="UTC")
    imported = new_store.get_scheduled_message("sched_daily")
    assert imported is not None
    assert imported.payload.knowledge_view is None


def test_locked_saved_ask_session_is_not_exported_and_schedule_moves_to_fresh_ask(
    tmp_path: Path,
) -> None:
    """C28: locked saved Ask threads never travel in team_transfer.schedules; schedules move to the fresh Ask thread."""

    from runtime_settings.instance_config import GatewayInstanceConfig
    from team_transfer.schedule_records import ScheduleRecordKind
    from ua_kernel.gateway_domain.sessions import LockSavedAskSessionOutcome
    from ua_kernel.knowledge.vocabulary import KNOWLEDGE_ASK_THREAD_PREFIX

    config_path, old_store = _old_instance(tmp_path / "old_locked_ask")
    old_config = GatewayInstanceConfig.load(config_path)
    repo = create_gateway_state_repository(old_config.state_storage_settings)

    # Create Ana's original Ask thread, a fresh Ask thread, and a second locked Ask thread.
    repo.create_session(
        session_key="sess_ask_locked_1",
        session_alias=f"{KNOWLEDGE_ASK_THREAD_PREFIX} · Ana",
        conversation_id="conv_ask_1",
        manager_agent_id="mgr_old",
        channel_name="website",
        user_id="usr_ana",
        chat_id="web-chat",
        owner_canonical_user_id="usr_ana",
    )
    repo.create_session(
        session_key="sess_ask_fresh",
        session_alias=f"{KNOWLEDGE_ASK_THREAD_PREFIX} · Ana · 2",
        conversation_id="conv_ask_2",
        manager_agent_id="mgr_old",
        channel_name="website",
        user_id="usr_ana",
        chat_id="web-chat",
        owner_canonical_user_id="usr_ana",
    )
    repo.create_session(
        session_key="sess_ask_locked_stale_ref",
        session_alias=f"{KNOWLEDGE_ASK_THREAD_PREFIX} · Ana · 3",
        conversation_id="conv_ask_3",
        manager_agent_id="mgr_old",
        channel_name="website",
        user_id="usr_ana",
        chat_id="web-chat",
        owner_canonical_user_id="usr_ana",
    )

    # Schedule 1 has a gateway_scheduled_targets row on sess_ask_locked_1; locking moves it to sess_ask_fresh.
    old_store.add(_schedule("sched_ask_moved", "usr_ana"), owner_vouched=True)
    repo.upsert_scheduled_target(
        scheduled_job_id="sched_ask_moved",
        session_key="sess_ask_locked_1",
        conversation_id="conv_sched_moved",
        owner_canonical_user_id="usr_ana",
    )
    with repo.session_transaction():
        lock_1 = repo.lock_saved_ask_session(
            "sess_ask_locked_1",
            saved_knowledge_page="personal/ask-20261217-2200-moved",
            expected_last_session_sequence=0,
        )
        assert lock_1.outcome is LockSavedAskSessionOutcome.LOCKED
        assert repo.reassign_scheduled_targets("sess_ask_locked_1", "sess_ask_fresh") == 1

    # Schedule 2 has NO gateway_scheduled_targets row, only an opaque delivery_ref pointing at a locked Ask thread.
    source = export_source(config_path)
    ensure_delivery_ref_key(source.layout)
    delivery_refs = DeliveryRefs.load(source.layout, source.team_id)
    stale_ref = delivery_refs.ref("sess_ask_locked_stale_ref")
    old_store.add(
        _schedule("sched_ask_stale_ref", "usr_ana", delivery_ref=stale_ref),
        owner_vouched=True,
    )
    lock_2 = repo.lock_saved_ask_session(
        "sess_ask_locked_stale_ref",
        saved_knowledge_page="personal/ask-20261217-2205-stale-ref",
        expected_last_session_sequence=0,
    )
    assert lock_2.outcome is LockSavedAskSessionOutcome.LOCKED

    exported = SchedulesSection().export(source, files={})  # type: ignore[arg-type]
    exported_session_keys = {
        rec["session"]["session_key"]
        for rec in exported.records
        if rec.get("kind") == ScheduleRecordKind.SESSION.value
    }
    assert "sess_ask_locked_1" not in exported_session_keys
    assert "sess_ask_locked_stale_ref" not in exported_session_keys
    assert "sess_ask_fresh" in exported_session_keys

    exported_targets = {
        rec["target"]["schedule_id"]: rec["target"]["session_key"]
        for rec in exported.records
        if rec.get("kind") == ScheduleRecordKind.SCHEDULED_TARGET.value
    }
    assert exported_targets["sched_ask_moved"] == "sess_ask_fresh"
    assert exported_targets["sched_ask_stale_ref"] == "sess_ask_fresh"

    # Full round-trip export + import confirms neither locked thread exists on the destination instance.
    archive = tmp_path / "locked_ask_transfer.uatransfer"
    export_team(
        source,
        archive,
        PASSPHRASE,
        owner_person_id="usr_ana",
        sections=SECTIONS,
        key_derivation=new_key_derivation(**FAST_KEYS),
    )
    with TransferReader.open(archive, PASSPHRASE) as reader:
        import_team(reader, tmp_path / "dest_locked_ask", dry_run=False, sections=SECTIONS)
    dest_config = GatewayInstanceConfig.load(tmp_path / "dest_locked_ask" / "instance_config.yaml")
    dest_repo = create_gateway_state_repository(dest_config.state_storage_settings)
    assert dest_repo.get_session("sess_ask_locked_1") is None
    assert dest_repo.get_session("sess_ask_locked_stale_ref") is None
    assert dest_repo.get_session("sess_ask_fresh") is not None
    assert dest_repo.get_scheduled_target("sched_ask_moved").session_key == "sess_ask_fresh"  # type: ignore[union-attr]
    assert dest_repo.get_scheduled_target("sched_ask_stale_ref").session_key == "sess_ask_fresh"  # type: ignore[union-attr]
