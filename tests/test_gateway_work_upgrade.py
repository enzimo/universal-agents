"""Tests for Unit 10: step 6a first-start gateway-work upgrade (A8, plan 13C.9)."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from nats.js.errors import NotFoundError

from ua_kernel.person_roles import PERSON_ROLE_ADMIN
from runtime_settings.instance_config import GatewayInstanceConfig
from custom_agents.conversation_attachments import has_valid_blob_ref
from custom_agents.schedule_store import ScheduleStore
from custom_messages.contracts.access_v2 import AccessNoticeKind
from custom_messages.contracts.attachments_v1 import UserTaskAttachment
from custom_messages.contracts.credentials_v1 import DELEGATE_CREDENTIAL_REQUEST_REFUSAL
from custom_messages.contracts.envelope_v1 import MessageEnvelope
from custom_messages.contracts.routing_v1 import MessageHeader, MessageMeta
from custom_messages.contracts.schedule_v1 import ScheduledMessage
from custom_messages.contracts.task_v1 import Task, TaskQuery
from custom_messages.enums import MessageMetaType, RequesterType
from custom_messages.wire.kinds import MAX_FRAME_BYTES
from custom_transport.protocol1.dead_letters import DeadLetterSetter
from custom_transport.protocol1.delivery_refs import DeliveryRefs, ensure_delivery_ref_key
from custom_transport.protocol1.host_keys import ensure_host_keys
from custom_transport.protocol1.work_blobs import canonical_sha256_b64url
from docker import launch_headless
from instance_upgrades.registry import default_upgrade_registry
from ua_kernel.ports.upgrades import UpgradeStepContext
from installation_authority.expected_hosts import (
    ExpectedHost,
    read_expected_hosts,
    write_expected_hosts,
)
from instance_upgrades.gateway_work import (
    CURRENT_UPGRADE_STAGE,
    DeadLetterRoomInsufficientError,
    GatewayWorkUpgradeIssue,
    LEGACY_CHAT_FIELDS,
    backfill_expected_host_edges,
    classify_legacy_work_message,
    drain_legacy_work_stream_with_host,
    gateway_work_upgrade_done,
    has_existing_instance_state,
    has_pending_gateway_work_report,
    upgrade_gateway_work,
)
from storage.access_repository import AccessRepository
from storage.runtime_snapshot_layout import canonical_json, payload_digest
from storage.sqlite_connection import connect_sqlite

TEAM = "team_example"
NOW = datetime(2026, 11, 29, 12, 0, 0, tzinfo=timezone.utc)


def _make_config(tmp_path: Path, *, team_id: str = TEAM) -> GatewayInstanceConfig:
    root = tmp_path / "instance"
    cfg = GatewayInstanceConfig(instance_name="inst_u10", instance_root=str(root))
    cfg.manager.team_id = team_id
    cfg.manager.response_queue_name = f"{team_id}_gateway_response"
    cfg.save()
    return cfg


def _run_gateway_work_step(
    config: GatewayInstanceConfig,
    config_path: Path,
    inherited_env: dict[str, str],
) -> Callable[[], None] | None:
    return (
        default_upgrade_registry()
        .step_by_id("gateway_work")
        .run(
            UpgradeStepContext(
                config=config,
                config_path=config_path,
                inherited_env=inherited_env,
                cli_entrypoint=launch_headless.resolve_python_entrypoint(
                    launch_headless.REPO_ROOT / "assistant_cli.py"
                ),
                run_child=launch_headless._run_upgrade_child,
                logger=launch_headless.LOGGER,
            )
        )
        .hook
    )


def _seed_legacy_tables(config: GatewayInstanceConfig) -> dict[str, Any]:
    """Populate realistic pre-6a agent-side and gateway-side SQLite tables with chat fields and local attachments."""

    mgr_path = Path(config.manager_storage_settings.sqlite_path or "")
    gw_path = Path(config.state_storage_settings.sqlite_path or "")
    mgr_path.parent.mkdir(parents=True, exist_ok=True)
    gw_path.parent.mkdir(parents=True, exist_ok=True)

    file_bytes = b"legacy uploaded document\n"
    sha_hex = hashlib.sha256(file_bytes).hexdigest()
    expected_b64 = canonical_sha256_b64url(sha_hex)

    def _legacy_att(att_id: str, *, include_digest: bool = True) -> dict[str, Any]:
        return {
            "attachment_id": att_id,
            "filename": f"{att_id}.txt",
            "content_type": "text/plain",
            "kind": "document",
            "size_bytes": len(file_bytes) if include_digest else 0,
            "sha256": sha_hex if include_digest else "",
            "storage_refs": [
                {
                    "storage_type": "local",
                    "location": f"/old/state/uploads/{att_id}.txt",
                    "size_bytes": len(file_bytes),
                    "sha256": sha_hex if include_digest else "",
                }
            ],
        }

    def _legacy_gc(session_key: str | None, *, schedule_id: str | None = None) -> dict[str, Any]:
        gc: dict[str, Any] = {
            "gateway_instance_name": "inst_u10",
            "canonical_user_id": "alice",
            "channel_name": "signal",
            "user_id": "+15550001111",
            "chat_id": "+15550001111",
            "thread_id": "thread-1",
            "delivery_mode": "interactive",
        }
        if session_key is not None:
            gc["session_key"] = session_key
        if schedule_id is not None:
            gc["scheduled_job_id"] = schedule_id
        return gc

    with connect_sqlite(str(mgr_path), row_factory=sqlite3.Row) as conn:
        # active_task_runtime + active_task_runtime_records
        conn.execute(
            """CREATE TABLE active_task_runtime (
                owner_agent_id TEXT PRIMARY KEY, owner_agent_name TEXT, team_id TEXT,
                owner_named_agent_type TEXT, runtime_state_json TEXT NOT NULL, updated_at TEXT
            )"""
        )
        conn.execute(
            """CREATE TABLE active_task_runtime_records (
                owner_agent_id TEXT NOT NULL, section TEXT NOT NULL, record_id TEXT NOT NULL,
                payload_json TEXT NOT NULL, payload_digest TEXT NOT NULL,
                PRIMARY KEY (owner_agent_id, section, record_id)
            )"""
        )
        snap_doc = {
            "tasks": {
                "task_snap_1": {
                    "meta": {"gateway_context": _legacy_gc("signal:alice:snap")},
                    "task": {"task_id": "task_snap_1", "attachments": [_legacy_att("att_snap")]},
                }
            }
        }
        conn.execute(
            "INSERT INTO active_task_runtime VALUES (?, ?, ?, ?, ?, ?)",
            ("lead_1", "Lead", TEAM, "TeamArchitect", canonical_json(snap_doc), NOW.isoformat()),
        )
        outbox_rec = {
            "record_id": "out_1",
            "meta": {"gateway_context": _legacy_gc("signal:alice:outbox")},
        }
        outbox_raw = canonical_json(outbox_rec)
        conn.execute(
            "INSERT INTO active_task_runtime_records VALUES (?, ?, ?, ?, ?)",
            ("lead_1", "turn_action_outbox", "out_1", outbox_raw, payload_digest(outbox_raw)),
        )
        # Unconvertible chat fields (no session_key, no delivery_ref) in active_task_runtime_records
        unconv_rec = {"meta": {"gateway_context": _legacy_gc(None)}}
        unconv_raw = canonical_json(unconv_rec)
        conn.execute(
            "INSERT INTO active_task_runtime_records VALUES (?, ?, ?, ?, ?)",
            ("lead_1", "tasks", "task_unconv", unconv_raw, payload_digest(unconv_raw)),
        )

        # retired_task_runtime
        conn.execute(
            """CREATE TABLE retired_task_runtime (
                archive_id TEXT PRIMARY KEY, owner_agent_id TEXT, owner_agent_name TEXT, team_id TEXT,
                owner_named_agent_type TEXT, runtime_state_json TEXT NOT NULL, records_json TEXT NOT NULL,
                updated_at TEXT, retired_at TEXT, reason TEXT
            )"""
        )
        retired_rec_payload = canonical_json({"meta": {"gateway_context": _legacy_gc("signal:alice:retired_rec")}})
        retired_records = [
            {
                "section": "tasks",
                "record_id": "t_ret_1",
                "payload_json": retired_rec_payload,
                "payload_digest": payload_digest(retired_rec_payload),
            }
        ]
        conn.execute(
            "INSERT INTO retired_task_runtime VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                "arch_1",
                "lead_old",
                "Lead",
                TEAM,
                "TeamArchitect",
                canonical_json({"meta": {"gateway_context": _legacy_gc("signal:alice:retired")}}),
                canonical_json(retired_records),
                NOW.isoformat(),
                NOW.isoformat(),
                "retired",
            ),
        )

        # agent_deferred_messages (1 convertible Task, 1 obsolete UserNotification, 1 obsolete DeliveryReceipt)
        conn.execute(
            """CREATE TABLE agent_deferred_messages (
                owner_agent_id TEXT PRIMARY KEY, owner_agent_name TEXT, team_id TEXT,
                owner_named_agent_type TEXT, messages_json TEXT NOT NULL, updated_at TEXT
            )"""
        )
        deferred_list = [
            {
                "msg_header": {"message_id": "msg_def_task"},
                "msg_meta": {"gateway_context": _legacy_gc("signal:alice:deferred")},
                "msg_content": {"task_id": "task_def_1", "attachments": [_legacy_att("att_def")]},
            },
            {
                "msg_header": {"message_id": "msg_def_notif"},
                "msg_meta": {"gateway_context": _legacy_gc("signal:alice:notif")},
                "msg_content": {"notification_id": "n1", "urgency": "normal", "text": "Hi"},
            },
            {
                "msg_header": {"message_id": "msg_def_receipt"},
                "msg_meta": {},
                "msg_content": {
                    "task_id": "t_rcpt",
                    "conversation_id": "conv_rcpt",
                    "delivery_via": "interactive",
                    "delivered_at": NOW.isoformat(),
                },
            },
        ]
        conn.execute(
            "INSERT INTO agent_deferred_messages VALUES (?, ?, ?, ?, ?, ?)",
            ("lead_1", "Lead", TEAM, "TeamArchitect", canonical_json(deferred_list), NOW.isoformat()),
        )

        # worker_task_handbacks
        conn.execute(
            """CREATE TABLE worker_task_handbacks (
                handback_id TEXT PRIMARY KEY, team_id TEXT, payload_json TEXT NOT NULL
            )"""
        )
        conn.execute(
            "INSERT INTO worker_task_handbacks VALUES (?, ?, ?)",
            ("hb_1", TEAM, canonical_json({"meta": {"gateway_context": _legacy_gc("signal:alice:hb")}})),
        )

        # scheduled_messages
        conn.execute(
            """CREATE TABLE scheduled_messages (
                schedule_id TEXT PRIMARY KEY, payload_json TEXT NOT NULL, schedule_json TEXT,
                claim_team_id TEXT, owner_canonical_user_id TEXT, delivery_ref TEXT
            )"""
        )
        sched_payload = {
            "schedule_id": "sched_1",
            "conversation_id": "conv_sched_1",
            "gateway_context": _legacy_gc("signal:alice:sched1", schedule_id="sched_1"),
        }
        conn.execute(
            "INSERT INTO scheduled_messages VALUES (?, ?, ?, ?, ?, ?)",
            ("sched_1", canonical_json(sched_payload), None, TEAM, "alice", None),
        )

        # scheduled_run_problems
        conn.execute(
            """CREATE TABLE scheduled_run_problems (
                team_id TEXT NOT NULL, schedule_id TEXT NOT NULL, failed_task_id TEXT NOT NULL,
                failed_json TEXT NOT NULL, recovered_json TEXT, PRIMARY KEY (team_id, schedule_id)
            )"""
        )
        conn.execute(
            "INSERT INTO scheduled_run_problems VALUES (?, ?, ?, ?, ?)",
            (
                TEAM,
                "sched_1",
                "task_sf_1",
                canonical_json({"meta": {"gateway_context": _legacy_gc("signal:alice:prob_f")}}),
                canonical_json({"meta": {"gateway_context": _legacy_gc("signal:alice:prob_r")}}),
            ),
        )

        # schedule_worker_bindings
        conn.execute(
            """CREATE TABLE schedule_worker_bindings (
                schedule_id TEXT PRIMARY KEY, team_id TEXT, payload_json TEXT,
                previous_binding_json TEXT, pending_schedule_json TEXT
            )"""
        )
        conn.execute(
            "INSERT INTO schedule_worker_bindings VALUES (?, ?, ?, ?, ?)",
            (
                "sched_1",
                TEAM,
                canonical_json({"gateway_context": _legacy_gc("signal:alice:bind")}),
                None,
                canonical_json({"gateway_context": _legacy_gc("signal:alice:pending_bind")}),
            ),
        )

        # completed_tasks
        conn.execute(
            """CREATE TABLE completed_tasks (
                archive_id TEXT PRIMARY KEY, task_id TEXT NOT NULL, team_id TEXT, task_data TEXT
            )"""
        )
        conn.execute(
            "INSERT INTO completed_tasks VALUES (?, ?, ?, ?)",
            (
                "comp_1",
                "task_done_1",
                TEAM,
                canonical_json({"gateway_context": _legacy_gc("signal:alice:archive")}),
            ),
        )

        # conversation_task_links (chat fields + valid local attachment + digest-less local attachment)
        conn.execute(
            """CREATE TABLE conversation_task_links (
                conversation_id TEXT NOT NULL, task_id TEXT NOT NULL,
                gateway_context_json TEXT, attachments_json TEXT,
                PRIMARY KEY (conversation_id, task_id)
            )"""
        )
        conn.execute(
            "INSERT INTO conversation_task_links VALUES (?, ?, ?, ?)",
            (
                "conv_1",
                "task_1",
                canonical_json(_legacy_gc("signal:alice:conv1")),
                canonical_json([_legacy_att("att_ok"), _legacy_att("att_nodigest", include_digest=False)]),
            ),
        )

        # person_held_rows (nested JSON strings + pinned memory chat keys)
        conn.execute(
            """CREATE TABLE person_held_rows (
                held_row_id TEXT PRIMARY KEY, team_id TEXT NOT NULL, person_id TEXT NOT NULL,
                position INTEGER NOT NULL, source_table TEXT NOT NULL, row_json TEXT NOT NULL, held_at TEXT NOT NULL
            )"""
        )
        held_conv_row = {
            "conversation_id": "conv_held",
            "task_id": "task_held",
            "gateway_context_json": canonical_json(_legacy_gc("signal:alice:held")),
            "attachments_json": canonical_json([_legacy_att("att_held")]),
        }
        held_pinned_row = {
            "fact_uuid": "fact_held_1",
            "source_gateway_session_key": "signal:alice:held_pin",
            "source_channel_name": "signal",
            "source_chat_id": "+15550001111",
            "source_thread_id": "t_held",
        }
        conn.execute(
            "INSERT INTO person_held_rows VALUES (?, ?, ?, ?, ?, ?, ?)",
            ("hr_1", TEAM, "bob", 1, "conversation_task_links", canonical_json(held_conv_row), NOW.isoformat()),
        )
        conn.execute(
            "INSERT INTO person_held_rows VALUES (?, ?, ?, ?, ?, ?, ?)",
            ("hr_2", TEAM, "bob", 2, "pinned_memory_facts_active", canonical_json(held_pinned_row), NOW.isoformat()),
        )

        # pinned_memory_facts_active & pinned_memory_fact_events
        conn.execute(
            """CREATE TABLE pinned_memory_facts_active (
                bank TEXT NOT NULL, team_id TEXT NOT NULL, canonical_user_id TEXT NOT NULL,
                memory_id INTEGER NOT NULL, fact_text TEXT NOT NULL,
                source_gateway_session_key TEXT, source_channel_name TEXT,
                source_chat_id TEXT, source_thread_id TEXT,
                PRIMARY KEY (bank, team_id, canonical_user_id, memory_id)
            )"""
        )
        conn.execute(
            "INSERT INTO pinned_memory_facts_active VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            ("usermem", TEAM, "alice", 1, "Likes coffee", "signal:alice:pin", "signal", "+1555", "th1"),
        )
        conn.execute(
            """CREATE TABLE pinned_memory_fact_events (
                event_id TEXT PRIMARY KEY, team_id TEXT NOT NULL,
                before_json TEXT NOT NULL, after_json TEXT NOT NULL,
                source_gateway_session_key TEXT, source_channel_name TEXT,
                source_chat_id TEXT, source_thread_id TEXT
            )"""
        )
        conn.execute(
            "INSERT INTO pinned_memory_fact_events VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (
                "ev_1",
                TEAM,
                canonical_json({"source_gateway_session_key": "signal:alice:ev", "channel_name": "signal"}),
                canonical_json({"source_chat_id": "+1555", "fact_text": "Likes coffee"}),
                "signal:alice:ev",
                "signal",
                "+1555",
                "th1",
            ),
        )
        conn.commit()

    # Gateway DB: gateway_held_guidance, gateway_deliveries, and gateway_questions with legacy
    # storage_type="local" attachments (no gateway_scheduled_targets table yet!).
    with connect_sqlite(str(gw_path), row_factory=sqlite3.Row) as conn:
        conn.execute(
            """CREATE TABLE gateway_held_guidance (
                correlation_id TEXT PRIMARY KEY, target_correlation_id TEXT NOT NULL,
                session_key TEXT NOT NULL, conversation_id TEXT, steering_json TEXT NOT NULL, created_at TEXT NOT NULL
            )"""
        )
        steering_doc = {
            "steering_type": "proactive_guidance",
            "guidance_text": "See attached",
            "attachments": [_legacy_att("att_guide")],
        }
        conn.execute(
            "INSERT INTO gateway_held_guidance VALUES (?, ?, ?, ?, ?, ?)",
            ("corr_g1", "corr_r1", "signal:alice:g1", "conv_1", canonical_json(steering_doc), NOW.isoformat()),
        )
        conn.execute(
            """CREATE TABLE gateway_deliveries (
                delivery_id TEXT PRIMARY KEY, correlation_id TEXT, session_key TEXT NOT NULL,
                origin_kind TEXT NOT NULL, payload_json TEXT NOT NULL, rendered_text TEXT NOT NULL,
                available_after TEXT NOT NULL, owner_canonical_user_id TEXT, status TEXT NOT NULL,
                created_at TEXT NOT NULL, delivered_at TEXT
            )"""
        )
        deliv_att = _legacy_att("att_deliv")
        deliv_att["content_type"] = "text/plain; charset=utf-8"
        deliv_payload = {
            "msg_meta": {"gateway_context": _legacy_gc("signal:alice:deliv")},
            "msg_content": {"task_id": "t_deliv_1", "attachments": [deliv_att]},
        }
        conn.execute(
            "INSERT INTO gateway_deliveries VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                "deliv_1",
                "corr_d1",
                "signal:alice:deliv",
                "task_result",
                canonical_json(deliv_payload),
                "Done",
                NOW.isoformat(),
                "alice",
                "pending",
                NOW.isoformat(),
                None,
            ),
        )
        conn.execute(
            """CREATE TABLE gateway_questions (
                task_query_id TEXT PRIMARY KEY, session_key TEXT NOT NULL, correlation_id TEXT NOT NULL,
                parent_task_id TEXT, conversation_id TEXT, owner_canonical_user_id TEXT,
                query_text TEXT NOT NULL, query_payload_json TEXT, created_at TEXT NOT NULL,
                queued_at TEXT NOT NULL, shown_at TEXT, status TEXT NOT NULL, closed_at TEXT
            )"""
        )
        q_att = _legacy_att("att_query")
        q_att["content_type"] = "not a valid mime"
        q_payload = {
            "task_query_id": "q_1",
            "gateway_context": _legacy_gc("signal:alice:q1"),
            "attachments": [q_att],
        }
        conn.execute(
            "INSERT INTO gateway_questions VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                "q_1",
                "signal:alice:q1",
                "corr_q1",
                "t_q1",
                "conv_1",
                "alice",
                "Need confirmation",
                canonical_json(q_payload),
                NOW.isoformat(),
                NOW.isoformat(),
                None,
                "open",
                None,
            ),
        )
        conn.commit()

    return {"expected_b64": expected_b64, "sha_hex": sha_hex, "mgr_path": mgr_path, "gw_path": gw_path}


def test_fresh_instance_writes_marker_without_touching_nats_and_second_start_is_noop(
    tmp_path: Path,
) -> None:
    config = _make_config(tmp_path)
    nats_called = False

    def _forbid_nats(_cfg: Any, _now: datetime) -> tuple[int, int, list[GatewayWorkUpgradeIssue]]:
        nonlocal nats_called
        nats_called = True
        raise AssertionError("Fresh instance should not touch NATS")

    # The gateway_work registry step on a fresh instance writes the marker without NATS and returns None.
    hook = _run_gateway_work_step(config, config.config_path, {})
    assert hook is None
    assert gateway_work_upgrade_done(config)
    assert not has_pending_gateway_work_report(config)
    assert not nats_called

    marker_before = config.layout.gateway_work_upgrade_path.read_text(encoding="utf-8")
    # Second start sees marker and does nothing.
    res2 = upgrade_gateway_work(config, drain_work_stream=_forbid_nats, now=NOW)
    assert res2.already_done is True
    assert not nats_called
    assert config.layout.gateway_work_upgrade_path.read_text(encoding="utf-8") == marker_before


def test_expected_hosts_edge_backfill_populates_missing_gateway_edges_only(tmp_path: Path) -> None:
    config = _make_config(tmp_path)
    gw_keys, _ = ensure_host_keys(config.layout, "gateway")
    lead_keys, _ = ensure_host_keys(config.layout, "manager")
    gw2_keys, _ = ensure_host_keys(config.layout, "gateway-web")
    write_expected_hosts(
        config.layout.trust_expected_hosts_path,
        {
            "gateway": ExpectedHost(
                "gateway", gw_keys.key_id, gw_keys.public_key_text, frozenset({"gateway"}), frozenset({TEAM}), edges={}
            ),
            "gateway-web": ExpectedHost(
                "gateway-web",
                gw2_keys.key_id,
                gw2_keys.public_key_text,
                frozenset({"gateway"}),
                frozenset({TEAM}),
                edges={TEAM: ("web",)},
            ),
            "manager": ExpectedHost(
                "manager", lead_keys.key_id, lead_keys.public_key_text, frozenset({"lead_host"}), frozenset({TEAM})
            ),
        },
    )

    backfilled = backfill_expected_host_edges(config.layout, team_id=TEAM)
    assert backfilled == ["gateway"]
    reloaded = read_expected_hosts(config.layout.trust_expected_hosts_path)
    assert reloaded["gateway"].edges == {TEAM: ("gateway",)}
    assert reloaded["gateway-web"].edges == {TEAM: ("web",)}
    assert reloaded["manager"].edges == {}
    # Second call changes nothing.
    assert backfill_expected_host_edges(config.layout, team_id=TEAM) == []


def test_upgrade_converts_all_agent_chat_fields_legacy_attachments_and_notifies_unconvertible(
    tmp_path: Path,
) -> None:
    config = _make_config(tmp_path)
    seeded = _seed_legacy_tables(config)
    ensure_delivery_ref_key(config.layout)
    refs = DeliveryRefs.load(config.layout, TEAM)

    # First-start launch hook returns a callable on an existing instance without the marker.
    hook = _run_gateway_work_step(config, config.config_path, {})
    assert hook is not None

    result = upgrade_gateway_work(config, check_nats=False, mark_nats_clean=True, now=NOW)
    assert result.already_done is False
    assert result.had_legacy_data is True
    assert result.notice_stored is True
    assert result.counts.chat_contexts_converted >= 10
    assert result.counts.chat_contexts_unconvertible == 1
    assert result.counts.pinned_memory_rows_cleared >= 3
    assert result.counts.scheduled_targets_backfilled == 1
    assert result.counts.attachments_converted == 7  # snap, def, conv_ok, held, guide, deliv, query
    assert result.counts.attachments_unconvertible == 1  # att_nodigest
    assert result.counts.deferred_messages_removed == 2  # UserNotification + DeliveryReceipt

    def _assert_valid_upgraded_attachment(
        raw_att: dict[str, Any], *, expected_name: str, expected_media_type: str = "text/plain"
    ) -> None:
        assert raw_att["storage_refs"] == [
            {
                "storage_type": "blob",
                "sha256": seeded["expected_b64"],
                "size": len(b"legacy uploaded document\n"),
                "media_type": expected_media_type,
                "name": expected_name,
            }
        ]
        validated = UserTaskAttachment.model_validate(raw_att)
        assert validated.blob_ref() == {
            "sha256": seeded["expected_b64"],
            "size": len(b"legacy uploaded document\n"),
            "media_type": expected_media_type,
            "name": expected_name,
        }
        assert has_valid_blob_ref(validated) is True

    # Verify ZERO legacy chat fields remain anywhere in the manager DB and delivery_refs match.
    with connect_sqlite(str(seeded["mgr_path"]), row_factory=sqlite3.Row) as conn:
        snap = json.loads(conn.execute("SELECT runtime_state_json FROM active_task_runtime").fetchone()[0])
        snap_gc = snap["tasks"]["task_snap_1"]["meta"]["gateway_context"]
        assert snap_gc["delivery_ref"] == refs.ref("signal:alice:snap")
        assert not (set(LEGACY_CHAT_FIELDS) & set(snap_gc))
        _assert_valid_upgraded_attachment(
            snap["tasks"]["task_snap_1"]["task"]["attachments"][0],
            expected_name="att_snap.txt",
        )

        # active_task_runtime_records payload_digest recomputed
        out_row = conn.execute(
            "SELECT payload_json, payload_digest FROM active_task_runtime_records WHERE record_id = 'out_1'"
        ).fetchone()
        assert out_row["payload_digest"] == payload_digest(out_row["payload_json"])
        out_doc = json.loads(out_row["payload_json"])
        assert out_doc["meta"]["gateway_context"]["delivery_ref"] == refs.ref("signal:alice:outbox")
        assert not (set(LEGACY_CHAT_FIELDS) & set(out_doc["meta"]["gateway_context"]))

        # unconvertible task had chat fields stripped (never left behind)
        unconv_doc = json.loads(
            conn.execute(
                "SELECT payload_json FROM active_task_runtime_records WHERE record_id = 'task_unconv'"
            ).fetchone()[0]
        )
        assert not (set(LEGACY_CHAT_FIELDS) & set(unconv_doc["meta"]["gateway_context"]))

        # retired_task_runtime state + nested records_json + digest
        ret_row = conn.execute("SELECT runtime_state_json, records_json FROM retired_task_runtime").fetchone()
        ret_state = json.loads(ret_row["runtime_state_json"])
        assert ret_state["meta"]["gateway_context"]["delivery_ref"] == refs.ref("signal:alice:retired")
        ret_recs = json.loads(ret_row["records_json"])
        assert ret_recs[0]["payload_digest"] == payload_digest(ret_recs[0]["payload_json"])
        assert json.loads(ret_recs[0]["payload_json"])["meta"]["gateway_context"]["delivery_ref"] == refs.ref(
            "signal:alice:retired_rec"
        )

        # agent_deferred_messages kept converted Task and dropped obsolete UserNotification + DeliveryReceipt
        deferred = json.loads(conn.execute("SELECT messages_json FROM agent_deferred_messages").fetchone()[0])
        assert len(deferred) == 1
        assert deferred[0]["msg_header"]["message_id"] == "msg_def_task"
        assert deferred[0]["msg_meta"]["gateway_context"]["delivery_ref"] == refs.ref("signal:alice:deferred")
        _assert_valid_upgraded_attachment(
            deferred[0]["msg_content"]["attachments"][0],
            expected_name="att_def.txt",
        )

        # scheduled_messages updated both JSON and delivery_ref column
        sched_row = conn.execute("SELECT payload_json, delivery_ref FROM scheduled_messages").fetchone()
        assert sched_row["delivery_ref"] == refs.ref("signal:alice:sched1")
        assert not (set(LEGACY_CHAT_FIELDS) & set(json.loads(sched_row["payload_json"])["gateway_context"]))

        # scheduled_run_problems + schedule_worker_bindings + completed_tasks + handbacks
        prob = conn.execute("SELECT failed_json, recovered_json FROM scheduled_run_problems").fetchone()
        assert json.loads(prob["failed_json"])["meta"]["gateway_context"]["delivery_ref"] == refs.ref(
            "signal:alice:prob_f"
        )
        assert json.loads(prob["recovered_json"])["meta"]["gateway_context"]["delivery_ref"] == refs.ref(
            "signal:alice:prob_r"
        )
        bind = conn.execute("SELECT payload_json, pending_schedule_json FROM schedule_worker_bindings").fetchone()
        assert json.loads(bind["payload_json"])["gateway_context"]["delivery_ref"] == refs.ref("signal:alice:bind")
        assert json.loads(bind["pending_schedule_json"])["gateway_context"]["delivery_ref"] == refs.ref(
            "signal:alice:pending_bind"
        )
        comp = json.loads(conn.execute("SELECT task_data FROM completed_tasks").fetchone()[0])
        assert comp["gateway_context"]["delivery_ref"] == refs.ref("signal:alice:archive")
        hb = json.loads(conn.execute("SELECT payload_json FROM worker_task_handbacks").fetchone()[0])
        assert hb["meta"]["gateway_context"]["delivery_ref"] == refs.ref("signal:alice:hb")

        # conversation_task_links
        ctl = conn.execute("SELECT gateway_context_json, attachments_json FROM conversation_task_links").fetchone()
        assert json.loads(ctl["gateway_context_json"])["delivery_ref"] == refs.ref("signal:alice:conv1")
        atts = json.loads(ctl["attachments_json"])
        _assert_valid_upgraded_attachment(atts[0], expected_name="att_ok.txt")
        assert atts[1]["storage_refs"] == []

        # person_held_rows
        held_rows = {
            r["held_row_id"]: json.loads(r["row_json"])
            for r in conn.execute("SELECT held_row_id, row_json FROM person_held_rows").fetchall()
        }
        held_gc = json.loads(held_rows["hr_1"]["gateway_context_json"])
        assert held_gc["delivery_ref"] == refs.ref("signal:alice:held")
        assert not (set(LEGACY_CHAT_FIELDS) & set(held_gc))
        _assert_valid_upgraded_attachment(
            json.loads(held_rows["hr_1"]["attachments_json"])[0],
            expected_name="att_held.txt",
        )
        assert held_rows["hr_2"]["source_gateway_session_key"] is None
        assert held_rows["hr_2"]["source_chat_id"] is None

        # pinned memory chat columns + event JSON cleared
        pin = conn.execute(
            "SELECT source_gateway_session_key, source_channel_name, source_chat_id, source_thread_id "
            "FROM pinned_memory_facts_active"
        ).fetchone()
        assert tuple(pin) == (None, None, None, None)
        ev = conn.execute(
            "SELECT before_json, after_json, source_gateway_session_key, source_chat_id FROM pinned_memory_fact_events"
        ).fetchone()
        assert ev["source_gateway_session_key"] is None and ev["source_chat_id"] is None
        assert json.loads(ev["before_json"])["source_gateway_session_key"] is None
        assert json.loads(ev["after_json"])["source_chat_id"] is None

    # Verify gateway DB: gateway_held_guidance, gateway_deliveries, gateway_questions converted +
    # gateway_scheduled_targets backfilled!
    with connect_sqlite(str(seeded["gw_path"]), row_factory=sqlite3.Row) as conn:
        steering = json.loads(conn.execute("SELECT steering_json FROM gateway_held_guidance").fetchone()[0])
        _assert_valid_upgraded_attachment(steering["attachments"][0], expected_name="att_guide.txt")

        deliv = json.loads(conn.execute("SELECT payload_json FROM gateway_deliveries").fetchone()[0])
        assert deliv["msg_meta"]["gateway_context"]["session_key"] == "signal:alice:deliv"
        _assert_valid_upgraded_attachment(
            deliv["msg_content"]["attachments"][0],
            expected_name="att_deliv.txt",
            expected_media_type="text/plain",
        )

        question = json.loads(conn.execute("SELECT query_payload_json FROM gateway_questions").fetchone()[0])
        assert question["gateway_context"]["session_key"] == "signal:alice:q1"
        _assert_valid_upgraded_attachment(
            question["attachments"][0],
            expected_name="att_query.txt",
            expected_media_type="application/octet-stream",
        )

        target = conn.execute(
            "SELECT session_key, conversation_id, owner_canonical_user_id FROM gateway_scheduled_targets "
            "WHERE scheduled_job_id = 'sched_1'"
        ).fetchone()
        assert target is not None
        assert target["session_key"] == "signal:alice:sched1"
        assert target["conversation_id"] == "conv_sched_1"
        assert target["owner_canonical_user_id"] == "alice"

    # Verify durable administrator Access Inbox notice recorded all 4 issues.
    access_repo = AccessRepository(config.manager_storage_settings)
    notices = [n for n, _read in access_repo.notices_for(TEAM, person_id="admin_1", roles=(PERSON_ROLE_ADMIN,))]
    upgrade_notices = [n for n in notices if n.kind is AccessNoticeKind.GATEWAY_WORK_UPGRADE]
    assert len(upgrade_notices) == 1
    # Regular members do not receive admin-only upgrade notices.
    assert [
        n for n, _read in access_repo.notices_for(TEAM, person_id="member_1", roles=("member",))
        if n.kind is AccessNoticeKind.GATEWAY_WORK_UPGRADE
    ] == []
    notice = upgrade_notices[0]
    assert notice.recipient_roles == (PERSON_ROLE_ADMIN,)
    assert "task_unconv" in notice.summary
    assert "att_nodigest" in notice.summary
    assert "msg_def_notif" in notice.summary
    assert "msg_def_receipt" in notice.summary

    # Second start changes nothing and returns None from launcher hook.
    assert _run_gateway_work_step(config, config.config_path, {}) is None
    res2 = upgrade_gateway_work(config, check_nats=False, now=NOW)
    assert res2.already_done is True


class _FakeStreamJS:
    """Minimal JetStream double for <prefix>_WORK and UA1_DLQ_<team> upgrade tests."""

    def __init__(self, *, dlq_max_bytes: int = 10 * 1024 * 1024, dlq_used_bytes: int = 0) -> None:
        self.streams: dict[str, dict[int, tuple[str, bytes, datetime]]] = {}
        self.consumers: dict[str, set[str]] = {}
        self.dlq_max_bytes = dlq_max_bytes
        self.dlq_used_bytes = dlq_used_bytes
        self.published: list[tuple[str, bytes, dict[str, str]]] = []
        self.deleted_seqs: list[tuple[str, int]] = []
        self.deleted_streams: list[str] = []
        self.get_msg_calls: int = 0
        self.before_delete_hook: Any = None
        self.fail_delete_seq: int | None = None

    def add_work_msg(self, stream: str, seq: int, subject: str, payload: bytes) -> None:
        self.streams.setdefault(stream, {})[seq] = (subject, payload, NOW)

    def add_empty_stream(self, stream: str) -> None:
        self.streams.setdefault(stream, {})

    async def stream_info(self, name: str) -> Any:
        if name.startswith("UA1_DLQ_"):
            return SimpleNamespace(
                config=SimpleNamespace(max_bytes=self.dlq_max_bytes),
                state=SimpleNamespace(bytes=self.dlq_used_bytes, messages=0, first_seq=0, last_seq=0),
            )
        msgs = self.streams.get(name)
        if msgs is None:
            raise NotFoundError(code=404, err_code=10059, description="stream not found")
        seqs = sorted(msgs)
        return SimpleNamespace(
            config=SimpleNamespace(max_bytes=-1),
            state=SimpleNamespace(
                bytes=sum(len(v[1]) for v in msgs.values()),
                messages=len(seqs),
                first_seq=seqs[0] if seqs else 0,
                last_seq=seqs[-1] if seqs else 0,
            ),
        )

    async def get_msg(
        self,
        stream: str,
        *,
        seq: int | None = None,
        subject: str | None = None,
        next: bool = False,
    ) -> Any:
        self.get_msg_calls += 1
        msgs = self.streams.get(stream, {})
        if next:
            start = int(seq or 1)
            for candidate in sorted(msgs):
                if candidate < start:
                    continue
                msg_subject, data, ts = msgs[candidate]
                if subject in (None, ">") or msg_subject == subject:
                    return SimpleNamespace(subject=msg_subject, data=data, time=ts, seq=candidate)
            raise NotFoundError(code=404, err_code=10037, description="no message found")
        if seq is None or seq not in msgs:
            raise NotFoundError(code=404, err_code=10037, description="no message found")
        msg_subject, data, ts = msgs[seq]
        return SimpleNamespace(subject=msg_subject, data=data, time=ts, seq=seq)

    async def publish(self, subject: str, payload: bytes, *, timeout: float = 5.0, headers: Any = None) -> Any:
        del timeout
        self.published.append((subject, payload, dict(headers or {})))
        self.dlq_used_bytes += len(payload)
        return SimpleNamespace(stream=f"UA1_DLQ_{TEAM}", seq=len(self.published))

    async def delete_msg(self, stream: str, seq: int) -> bool:
        if self.before_delete_hook is not None:
            self.before_delete_hook(stream, seq)
        if self.fail_delete_seq is not None and seq == self.fail_delete_seq:
            raise RuntimeError(f"simulated NATS failure deleting seq {seq}")
        self.streams.get(stream, {}).pop(seq, None)
        self.deleted_seqs.append((stream, seq))
        return True

    async def delete_consumer(self, stream: str, consumer: str) -> bool:
        group = self.consumers.get(stream, set())
        if consumer not in group:
            raise NotFoundError(code=404, err_code=10014, description="consumer not found")
        group.remove(consumer)
        return True

    async def delete_stream(self, name: str) -> bool:
        if name not in self.streams:
            raise NotFoundError(code=404, err_code=10059, description="stream not found")
        self.streams.pop(name, None)
        self.consumers.pop(name, None)
        self.deleted_streams.append(name)
        return True


def _fake_live_host(js: _FakeStreamJS) -> Any:
    from custom_transport.protocol1.live import LiveHost
    from tests.test_protocol1_durable_receiver import example_identity
    from tests.test_protocol1_trust_kernel import fixtures

    gw_id = example_identity("gateway-1", "test-gateway-key-1", 1)

    class _FakeNC:
        def jetstream(self) -> _FakeStreamJS:
            return js

    return LiveHost(_FakeNC(), gw_id, fixtures.trust_store(), clock=lambda: NOW)


@pytest.mark.asyncio
async def test_legacy_work_stream_dlq_room_check_drains_all_and_deletes_legacy_streams() -> None:
    from instance_upgrades.gateway_work import _legacy_durable_name, _legacy_prefix

    prefix = _legacy_prefix(TEAM, None)
    work_stream = f"{TEAM.upper()}_WORK"
    real_lead_consumer = _legacy_durable_name(f"{prefix}_lead_{TEAM}")

    real_user_task_env = MessageEnvelope(
        msg_content=Task(task_id="t_req_1", task_type=MessageMetaType.REQUEST, description="hello"),
        msg_header=MessageHeader(from_agent_id="gateway", to_routing_path="lead_1"),
        msg_meta=MessageMeta(requester_type=RequesterType.USER_REQUESTER, msg_correlation_id="corr_req_1"),
    )
    real_user_query_env = MessageEnvelope(
        msg_content=TaskQuery(
            task_query_id="q_1",
            query_type=MessageMetaType.RESPONSE,
            parent_task_id="t_res_1",
            message="yes",
        ),
        msg_header=MessageHeader(from_agent_id="gateway", to_routing_path="lead_1"),
        msg_meta=MessageMeta(requester_type=RequesterType.USER_REQUESTER, msg_correlation_id="corr_ans_1"),
    )

    moved_payloads = [
        # 1. Gateway request on deleted .lead.work (real MessageEnvelope -> requester_type="user_req")
        (1, f"{prefix}.lead.work", real_user_task_env.model_dump_json().encode()),
        # 2. Task result on gateway response subject
        (2, f"{prefix}.gateway.{TEAM}_gateway_response.response", json.dumps({
            "msg_meta": {"msg_correlation_id": "corr_res_1"},
            "msg_content": {"message_class": "Task", "task_id": "t_res_1", "task_type": "response"},
        }).encode()),
        # 3. TaskQuery question on gateway response subject
        (3, f"{prefix}.gateway.{TEAM}_gateway_response.response", json.dumps({
            "msg_meta": {"msg_correlation_id": "corr_q_1"},
            "msg_content": {"message_class": "TaskQuery", "task_query_id": "q_1", "parent_task_id": "t_res_1"},
        }).encode()),
        # 4. Person's TaskQuery answer addressed to agent.<id>.work (real MessageEnvelope -> requester_type="user_req")
        (4, f"{prefix}.agent.lead_1.work", real_user_query_env.model_dump_json().encode()),
        # 5. UserNotification
        (5, f"{prefix}.gateway.{TEAM}_gateway_response.response", json.dumps({
            "msg_meta": {"msg_correlation_id": "corr_n_1"},
            "msg_content": {"message_class": "UserNotification", "notification_id": "n_1", "urgency": "normal", "text": "hi"},
        }).encode()),
        # 6. DeliveryReceipt
        (6, f"{prefix}.agent.lead_1.work", json.dumps({
            "msg_meta": {},
            "msg_content": {
                "message_class": "DeliveryReceipt",
                "task_id": "t_1",
                "conversation_id": "c_1",
                "delivery_via": "interactive",
                "delivered_at": NOW.isoformat(),
            },
        }).encode()),
        # 7. Oversized moved message (> MAX_FRAME_BYTES -> raw.stored = False)
        (7, f"{prefix}.lead.work", (b'{"msg_content":{"message_class":"Task","task_id":"t_big","pad":"' + b"x" * MAX_FRAME_BYTES + b'"}}')),
        # 8. Non-moved class on deleted <prefix>.lead.work MUST still be set aside (C68),
        #    placed past a 1,000,000-sequence deleted gap to verify next=True O(messages) scan.
        (1_000_000, f"{prefix}.lead.work", json.dumps({
            "msg_content": {"message_class": "AfterActionReport", "task_id": "t_aar_stranded"},
        }).encode()),
        # 9-16. Step 6b: all 6 newly moved credential form / manual signup / tool setup classes.
        (1_000_001, f"{prefix}.gateway.{TEAM}_gateway_response.response", json.dumps({
            "msg_content": {"message_class": "SecureCredentialCollectionRequest", "credential_request_id": "cred_1", "parent_task_id": "t_1"},
        }).encode()),
        (1_000_002, f"{prefix}.gateway.{TEAM}_gateway_response.response", json.dumps({
            "msg_content": {"message_class": "ToolSetupRequestV1", "setup_request_id": "ts_1", "parent_task_id": "t_1"},
        }).encode()),
        (1_000_003, f"{prefix}.gateway.{TEAM}_gateway_response.response", json.dumps({
            "msg_content": {"message_class": "SignupAutomationRequest", "signup_request_id": "sr_1", "parent_task_id": "t_1"},
        }).encode()),
        (1_000_004, f"{prefix}.agent.lead_1.work", json.dumps({
            "msg_header": {"from_agent_id": "gateway"},
            "msg_meta": {"requester_type": "user_req"},
            "msg_content": {"message_class": "SecureCredentialCollectionResult", "credential_request_id": "cred_1", "status": "credential_stored", "parent_task_id": "t_1"},
        }).encode()),
        (1_000_005, f"{prefix}.agent.lead_1.work", json.dumps({
            "msg_header": {"from_agent_id": "worker_1"},
            "msg_meta": {"requester_type": "agent_req"},
            "msg_content": {"message_class": "SecureCredentialCollectionResult", "credential_request_id": "cred_forged", "status": "credential_stored", "parent_task_id": "t_1", "continue_task": True},
        }).encode()),
        (1_000_006, f"{prefix}.agent.lead_1.work", json.dumps({
            "msg_content": {"message_class": "ToolSetupResultV1", "setup_request_id": "ts_1", "status": "completed", "parent_task_id": "t_1"},
        }).encode()),
        (1_000_007, f"{prefix}.agent.lead_1.work", json.dumps({
            "msg_content": {"message_class": "SignupAutomationResult", "signup_request_id": "sr_1", "status": "signup_failed", "parent_task_id": "t_1"},
        }).encode()),
        # 17-19. Step 7a: agent-to-agent credential/signup escalations and legacy delegate refusal all moved to protocol 1.
        (1_000_008, f"{prefix}.agent.lead_1.work", json.dumps({
            "msg_header": {"from_agent_id": "worker_1"},
            "msg_meta": {"requester_type": "agent_req"},
            "msg_content": {"message_class": "SecureCredentialCollectionRequest", "credential_request_id": "col_del_1", "parent_task_id": "t_sub_1"},
        }).encode()),
        (1_000_009, f"{prefix}.agent.lead_1.work", json.dumps({
            "msg_header": {"from_agent_id": "worker_1"},
            "msg_meta": {"requester_type": "agent_req"},
            "msg_content": {"message_class": "SignupAutomationRequest", "signup_request_id": "sr_del_1", "parent_task_id": "t_sub_1"},
        }).encode()),
        (1_000_010, f"{prefix}.agent.worker_1.work", json.dumps({
            "msg_header": {"from_agent_id": "lead_1"},
            "msg_meta": {"requester_type": "agent_req"},
            "msg_content": {
                "message_class": "SecureCredentialCollectionResult",
                "credential_request_id": "col_del_1",
                "status": "credential_unavailable",
                "error": DELEGATE_CREDENTIAL_REQUEST_REFUSAL,
                "continue_task": True,
                "parent_task_id": "t_sub_1",
            },
        }).encode()),
        # Stage 4 (Step 7b): non-operational TaskSteering, ControlInstruction, and WorkerTaskHandbackV1 move to protocol 1.
        (1_000_011, f"{prefix}.agent.lead_1.control", json.dumps({
            "msg_content": {"message_class": "TaskSteering", "steering_type": "proactive_guidance"},
        }).encode()),
        (1_000_012, f"{prefix}.agent.worker_1.control", json.dumps({
            "msg_content": {"message_class": "ControlInstruction", "type": "control"},
        }).encode()),
        (1_000_013, f"{prefix}.agent.lead_1.work", json.dumps({
            "msg_content": {"message_class": "WorkerTaskHandbackV1", "handback_id": "hb_stream_1"},
        }).encode()),
        # Stage 5 (Step 8): all five moved operational classes (including gateway TaskSteering STATUS) move to protocol 1.
        (1_000_014, f"{prefix}.gateway.user_queue.response", json.dumps({
            "msg_content": {"message_class": "TaskSteering", "steering_type": "status"},
        }).encode()),
        (1_000_015, f"{prefix}.agent.lead_1.work", json.dumps({
            "msg_content": {"message_class": "ManagerRuntimeWorkCommand", "action": "cancel", "scope": "user"},
        }).encode()),
        (1_000_016, f"{prefix}.agent.lead_1.work", json.dumps({
            "msg_content": {"message_class": "PersonStandingCommandV1", "person_id": "alice", "standing": "disabled"},
        }).encode()),
        (1_000_017, f"{prefix}.agent.lead_1.work", json.dumps({
            "msg_content": {"message_class": "TaskProgressStatus", "status_type": "request"},
        }).encode()),
        (1_000_018, f"{prefix}.agent.lead_1.work", json.dumps({
            "msg_content": {"message_class": "TaskStatus", "status_type": "request", "task_id": "t1"},
        }).encode()),
        # Stage 6 (Step 9): AccessRequestResolvedV1 moved to protocol 1 (access.resolved / access.decision).
        (1_000_019, f"{prefix}.agent.lead_1.work", json.dumps({
            "msg_content": {"message_class": "AccessRequestResolvedV1", "request_id": "req_1"},
        }).encode()),
    ]

    stage7_payloads = [
        # Stage 7 drains EVERY remaining message in <prefix>_WORK: delegated Tasks,
        # ScheduledMessage (with or without explicit message_class), and unreadable bytes.
        (13, f"{prefix}.type.researcher.work", json.dumps({
            "msg_meta": {"requester_type": "agent_req"},
            "msg_content": {"message_class": "Task", "task_id": "t_sub_1", "parent_task_id": "t_root_1", "task_type": "request"},
        }).encode()),
        (14, f"{prefix}.agent.lead_1.work", json.dumps({
            "msg_content": {
                "message_class": "ScheduledMessage",
                "schedule_id": "sched_step10_1",
                "payload": {"message_class": "Task", "task_id": "t_sched_10", "task_type": "request"},
            },
        }).encode()),
        (15, f"{prefix}.agent.lead_1.work", b"\xff\xfenot-valid-json"),
    ]
    all_payloads = [*moved_payloads, *stage7_payloads]
    dead_letter_stream = f"{TEAM.upper()}_DEAD_LETTER"

    # Verify Stage-7 classification drains every message and labels unreadable bytes "unreadable".
    for _seq, subj, raw in all_payloads:
        cls_name = classify_legacy_work_message(raw)
        assert cls_name, subj
        if raw == b"\xff\xfenot-valid-json":
            assert cls_name == "unreadable"

    # 1. Insufficient UA1_DLQ room stops with a plain error citing dead_letter (F21) and changes NOTHING
    #    (neither <prefix>_WORK nor <prefix>_DEAD_LETTER is mutated or deleted).
    tight_js = _FakeStreamJS(dlq_max_bytes=1024, dlq_used_bytes=900)
    tight_js.consumers[work_stream] = {real_lead_consumer, f"{TEAM}_{TEAM}", f"lead_{TEAM}"}
    tight_js.add_empty_stream(dead_letter_stream)
    for seq, subj, raw in all_payloads:
        tight_js.add_work_msg(work_stream, seq, subj, raw)
    with pytest.raises(DeadLetterRoomInsufficientError, match="Nothing in the old work stream was changed") as exc_dlq:
        await drain_legacy_work_stream_with_host(
            js=tight_js,
            setter=DeadLetterSetter(_fake_live_host(tight_js)),
            team_id=TEAM,
            subject_prefix=prefix,
            now=NOW,
        )
    assert "transport.queues.max_bytes.dead_letter" in str(exc_dlq.value)
    assert "transport.queues.max_bytes.dlq" not in str(exc_dlq.value)
    assert tight_js.published == []
    assert tight_js.deleted_seqs == []
    assert tight_js.deleted_streams == []
    assert set(tight_js.streams[work_stream]) == {seq for seq, _, _ in all_payloads}
    assert dead_letter_stream in tight_js.streams
    assert real_lead_consumer in tight_js.consumers[work_stream]

    # 2. Sufficient UA1_DLQ room sets aside EVERY remaining message in <prefix>_WORK,
    #    deletes every sequence, removes obsolete lead consumers, and deletes BOTH legacy streams!
    roomy_js = _FakeStreamJS(dlq_max_bytes=10 * 1024 * 1024)
    roomy_js.consumers[work_stream] = {real_lead_consumer, f"{TEAM}_{TEAM}", f"lead_{TEAM}", "other_worker_consumer"}
    roomy_js.add_empty_stream(dead_letter_stream)
    for seq, subj, raw in all_payloads:
        roomy_js.add_work_msg(work_stream, seq, subj, raw)

    set_aside, deleted_consumers, deleted_streams, issues = await drain_legacy_work_stream_with_host(
        js=roomy_js,
        setter=DeadLetterSetter(_fake_live_host(roomy_js)),
        team_id=TEAM,
        subject_prefix=prefix,
        now=NOW,
    )
    assert set_aside == len(all_payloads)
    assert deleted_consumers == 3
    assert deleted_streams == 2
    assert len(issues) == len(all_payloads)
    assert work_stream not in roomy_js.streams
    assert dead_letter_stream not in roomy_js.streams
    assert roomy_js.deleted_streams == [work_stream, dead_letter_stream]
    assert {seq for _s, seq in roomy_js.deleted_seqs} == {seq for seq, _subj, _raw in all_payloads}
    # C68: O(existing_messages) RPCs via next=True despite the 1,000,000-sequence gap!
    assert roomy_js.get_msg_calls == len(all_payloads)

    # ScheduledMessage notice carries payload.task_id and schedule_id (C03).
    sched_issue = next(i for i in issues if i.record_id == "seq:14")
    assert "task_id=t_sched_10" in sched_issue.detail
    assert "request_id=sched_step10_1" in sched_issue.detail
    assert "send it again" in sched_issue.detail
    unreadable_issue = next(i for i in issues if i.record_id == "seq:15")
    assert "class=unreadable" in unreadable_issue.detail

    # Check dlq.notice frames: oversized #7 has raw.stored=False.
    raw_pubs = [p for p in roomy_js.published if ".dlq.raw." in p[0]]
    notice_pubs = [p for p in roomy_js.published if ".dlq.notice." in p[0]]
    assert len(raw_pubs) == len(all_payloads) - 1
    assert len(notice_pubs) == len(all_payloads)
    notices_by_seq = {
        json.loads(payload)["body"]["original"]["stream_sequence"]: json.loads(payload)["body"]
        for _subj, payload, _hdrs in notice_pubs
    }
    for seq in (
        1, 2, 3, 4, 5, 6, 13, 14, 15, 1_000_000,
        1_000_001, 1_000_002, 1_000_003, 1_000_004, 1_000_005, 1_000_006, 1_000_007,
        1_000_008, 1_000_009, 1_000_010, 1_000_011, 1_000_012, 1_000_013,
        1_000_014, 1_000_015, 1_000_016, 1_000_017, 1_000_018, 1_000_019,
    ):
        assert notices_by_seq[seq]["reason"] == "upgrade_old_format"
        assert notices_by_seq[seq]["raw"]["stored"] is True
    assert notices_by_seq[7]["reason"] == "upgrade_old_format"
    assert notices_by_seq[7]["raw"]["stored"] is False


def test_pending_report_recovers_notice_after_crash_and_cli_subcommand_works(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Crash-safe pending report delivers Access Inbox notice on retry, and CLI upgrade gateway-work runs idempotently."""
    import subprocess
    import sys

    from instance_upgrades.gateway_work import _write_pending_report

    config = _make_config(tmp_path)
    _seed_legacy_tables(config)

    # Simulate a crash after DB commit / before Access Inbox notice by writing a pending report.
    pending_issue = GatewayWorkUpgradeIssue(
        category="queued_message_set_aside",
        table=f"{TEAM.upper()}_WORK",
        record_id="seq:99",
        reason="upgrade_old_format",
        detail="class=Task, copy_id=deadbeef, task_id=task_crashed",
    )
    _write_pending_report(
        config.layout.gateway_work_pending_report_path,
        team_id=TEAM,
        issues=[pending_issue],
        now=NOW,
    )
    assert has_pending_gateway_work_report(config)
    # Launcher sees the pending report and schedules the upgrade hook.
    assert _run_gateway_work_step(config, config.config_path, {}) is not None

    # Run via real CLI subcommand (`assistant_cli.py upgrade gateway-work --config ... --skip-nats`).
    repo_root = Path(__file__).resolve().parents[1]
    run1 = subprocess.run(
        [
            sys.executable,
            str(repo_root / "assistant_cli.py"),
            "upgrade",
            "gateway-work",
            "--config",
            str(config.config_path),
            "--skip-nats",
        ],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )
    assert run1.returncode == 0, run1.stderr + run1.stdout
    assert "deleted 0 legacy stream(s)" in run1.stdout
    # F4 (F-01): --skip-nats upgrades local DBs and delivers pending notices, but leaves
    # nats_checked=False so the next normal online start still inspects/deletes legacy streams.
    assert not gateway_work_upgrade_done(config)
    assert _run_gateway_work_step(config, config.config_path, {}) is not None
    assert not has_pending_gateway_work_report(config)

    notices = [
        n
        for n, _read in AccessRepository(config.manager_storage_settings).notices_for(
            TEAM, person_id="admin_1", roles=(PERSON_ROLE_ADMIN,)
        )
    ]
    upgrade_notices = [n for n in notices if n.kind is AccessNoticeKind.GATEWAY_WORK_UPGRADE]
    assert len(upgrade_notices) == 1
    assert "task_crashed" in upgrade_notices[0].summary
    assert "seq:99" in upgrade_notices[0].summary

    # Second CLI --skip-nats invocation reports local upgrade already completed and changes nothing.
    marker_before = config.layout.gateway_work_upgrade_path.read_text(encoding="utf-8")
    run2 = subprocess.run(
        [
            sys.executable,
            str(repo_root / "assistant_cli.py"),
            "upgrade",
            "gateway-work",
            "--config",
            str(config.config_path),
            "--skip-nats",
        ],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )
    assert run2.returncode == 0, run2.stderr + run2.stdout
    assert "already completed" in run2.stdout
    assert config.layout.gateway_work_upgrade_path.read_text(encoding="utf-8") == marker_before

    # Subsequent online start (check_nats=True) runs NATS drain/deletion and completes the marker.
    online_res = upgrade_gateway_work(config, drain_work_stream=lambda _c, _n: (0, 0, 2, []), now=NOW)
    assert online_res.already_done is False
    assert online_res.counts.legacy_streams_deleted == 2
    assert gateway_work_upgrade_done(config)
    assert _run_gateway_work_step(config, config.config_path, {}) is None
    del monkeypatch


def test_c65_real_scheduled_message_adds_delivery_ref_column_and_updates_held_rows(
    tmp_path: Path,
) -> None:
    """C65: Real ScheduledMessage in schedule_json + Task in payload_json on a 0.9.x table without delivery_ref."""

    config = _make_config(tmp_path)
    mgr_path = Path(config.manager_storage_settings.sqlite_path or "")
    gw_path = Path(config.state_storage_settings.sqlite_path or "")
    mgr_path.parent.mkdir(parents=True, exist_ok=True)
    gw_path.parent.mkdir(parents=True, exist_ok=True)
    ensure_delivery_ref_key(config.layout)
    refs = DeliveryRefs.load(config.layout, TEAM)

    task = Task(
        task_id="task_real_sched_1",
        task_type=MessageMetaType.REQUEST,
        description="Check nightly report",
    )
    sched = ScheduledMessage(
        schedule_id="sched_real_1",
        schedule_name="Nightly check",
        payload=task,
        interval_ms=3_600_000,
        next_fire_at=NOW.isoformat(),
        created_at=NOW.isoformat(),
        claim_team_id=TEAM,
    )
    # Simulate 0.9.x schedule_json where payload_meta.gateway_context held raw chat fields.
    sched_dict = json.loads(sched.model_dump_json())
    sched_dict["payload_meta"] = {
        "requester_type": RequesterType.USER_REQUESTER.value,
        "conversation_id": "conv_real_sched_1",
        "gateway_context": {
            "gateway_instance_name": "inst_u10",
            "canonical_user_id": "alice",
            "session_key": "signal:alice:real_sched_1",
            "channel_name": "signal",
            "user_id": "+15550001111",
            "chat_id": "+15550001111",
            "thread_id": "thread-real",
            "delivery_mode": "interactive",
        },
    }
    held_task = Task(
        task_id="task_held_sched_2",
        task_type=MessageMetaType.REQUEST,
        description="Held schedule",
    )
    held_sched = ScheduledMessage(
        schedule_id="sched_held_2",
        schedule_name="Held nightly",
        payload=held_task,
        interval_ms=3_600_000,
        next_fire_at=NOW.isoformat(),
        created_at=NOW.isoformat(),
        claim_team_id=TEAM,
    )
    held_sched_dict = json.loads(held_sched.model_dump_json())
    held_sched_dict["payload_meta"] = {
        "conversation_id": "conv_held_sched_2",
        "gateway_context": {
            "gateway_instance_name": "inst_u10",
            "canonical_user_id": "bob",
            "session_key": "signal:bob:held_sched_2",
            "channel_name": "signal",
            "chat_id": "+15550002222",
            "delivery_mode": "interactive",
        },
    }

    # Pre-step-5/0.9.x scheduled_messages schema: NO delivery_ref column!
    with connect_sqlite(str(mgr_path), row_factory=sqlite3.Row) as conn:
        conn.execute(
            """CREATE TABLE scheduled_messages (
                schedule_id TEXT PRIMARY KEY,
                payload_json TEXT NOT NULL,
                schedule_json TEXT,
                schedule_name TEXT,
                objective_id TEXT,
                interval_ms INTEGER,
                cron_expression TEXT,
                repeat_count INTEGER,
                remaining_count INTEGER,
                next_fire_at TEXT NOT NULL,
                paused_until TEXT,
                expires_at_utc TEXT,
                created_at TEXT NOT NULL,
                enabled INTEGER NOT NULL DEFAULT 1,
                claim_team_id TEXT,
                claim_named_agent_type TEXT,
                claim_agent_id TEXT,
                owner_canonical_user_id TEXT
            )"""
        )
        conn.execute(
            """INSERT INTO scheduled_messages (
                schedule_id, payload_json, schedule_json, schedule_name, interval_ms,
                next_fire_at, created_at, enabled, claim_team_id, owner_canonical_user_id
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                "sched_real_1",
                task.model_dump_json(),
                canonical_json(sched_dict),
                "Nightly check",
                3_600_000,
                NOW.isoformat(),
                NOW.isoformat(),
                1,
                TEAM,
                "alice",
            ),
        )
        conn.execute(
            """CREATE TABLE person_held_rows (
                held_row_id TEXT PRIMARY KEY, team_id TEXT NOT NULL, person_id TEXT NOT NULL,
                position INTEGER NOT NULL, source_table TEXT NOT NULL, row_json TEXT NOT NULL, held_at TEXT NOT NULL
            )"""
        )
        held_sched_row = {
            "schedule_id": "sched_held_2",
            "payload_json": held_task.model_dump_json(),
            "schedule_json": canonical_json(held_sched_dict),
            "claim_team_id": TEAM,
            "owner_canonical_user_id": "bob",
            "delivery_ref": None,
        }
        conn.execute(
            "INSERT INTO person_held_rows VALUES (?, ?, ?, ?, ?, ?, ?)",
            ("hr_sched_2", TEAM, "bob", 1, "scheduled_messages", canonical_json(held_sched_row), NOW.isoformat()),
        )
        conn.commit()

    result = upgrade_gateway_work(config, check_nats=False, now=NOW)
    assert result.already_done is False
    assert result.counts.scheduled_targets_backfilled == 2

    expected_ref_1 = refs.ref("signal:alice:real_sched_1")
    expected_ref_2 = refs.ref("signal:bob:held_sched_2")

    # ScheduleStore.delivery_ref_of reads the newly added & populated delivery_ref column.
    store = ScheduleStore(storage_settings=config.manager_storage_settings)
    assert store.delivery_ref_of("sched_real_1") == expected_ref_1

    with connect_sqlite(str(mgr_path), row_factory=sqlite3.Row) as conn:
        row = conn.execute(
            "SELECT schedule_json, delivery_ref FROM scheduled_messages WHERE schedule_id = 'sched_real_1'"
        ).fetchone()
        assert row["delivery_ref"] == expected_ref_1
        updated_sched = json.loads(row["schedule_json"])
        gc = updated_sched["payload_meta"]["gateway_context"]
        assert gc["delivery_ref"] == expected_ref_1
        assert not (set(LEGACY_CHAT_FIELDS) & set(gc))

        held = json.loads(
            conn.execute("SELECT row_json FROM person_held_rows WHERE held_row_id = 'hr_sched_2'").fetchone()[0]
        )
        assert held["delivery_ref"] == expected_ref_2
        held_gc = json.loads(held["schedule_json"])["payload_meta"]["gateway_context"]
        assert held_gc["delivery_ref"] == expected_ref_2
        assert not (set(LEGACY_CHAT_FIELDS) & set(held_gc))

    # Gateway DB did not exist beforehand, yet was created and backfilled for both schedules!
    assert gw_path.is_file()
    with connect_sqlite(str(gw_path), row_factory=sqlite3.Row) as conn:
        targets = {
            r["scheduled_job_id"]: dict(r)
            for r in conn.execute(
                "SELECT scheduled_job_id, session_key, conversation_id, owner_canonical_user_id "
                "FROM gateway_scheduled_targets"
            ).fetchall()
        }
        assert targets["sched_real_1"] == {
            "scheduled_job_id": "sched_real_1",
            "session_key": "signal:alice:real_sched_1",
            "conversation_id": "conv_real_sched_1",
            "owner_canonical_user_id": "alice",
        }
        assert targets["sched_held_2"] == {
            "scheduled_job_id": "sched_held_2",
            "session_key": "signal:bob:held_sched_2",
            "conversation_id": "conv_held_sched_2",
            "owner_canonical_user_id": "bob",
        }


def test_c66_gateway_commit_failure_preserves_manager_session_key_and_missing_gateway_db_is_created(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """C66: Separate gateway DB failure rolls back manager DB so session_key is intact for retry."""

    import instance_upgrades.gateway_work as gw_mod

    config = _make_config(tmp_path)
    mgr_path = Path(config.manager_storage_settings.sqlite_path or "")
    gw_path = Path(config.state_storage_settings.sqlite_path or "")
    mgr_path.parent.mkdir(parents=True, exist_ok=True)
    # Intentionally do NOT create gw_path on disk yet!
    assert not gw_path.exists()

    sched_doc = {
        "schedule_id": "sched_fail_1",
        "payload": {"task_id": "t_fail_1", "conversation_id": "conv_fail_1"},
        "payload_meta": {
            "gateway_context": {
                "canonical_user_id": "alice",
                "session_key": "signal:alice:fail_1",
                "channel_name": "signal",
            }
        },
    }
    with connect_sqlite(str(mgr_path), row_factory=sqlite3.Row) as conn:
        conn.execute(
            """CREATE TABLE scheduled_messages (
                schedule_id TEXT PRIMARY KEY, payload_json TEXT NOT NULL, schedule_json TEXT,
                claim_team_id TEXT, owner_canonical_user_id TEXT
            )"""
        )
        conn.execute(
            "INSERT INTO scheduled_messages VALUES (?, ?, ?, ?, ?)",
            ("sched_fail_1", canonical_json({"task_id": "t_fail_1", "conversation_id": "conv_fail_1"}), canonical_json(sched_doc), TEAM, "alice"),
        )
        conn.commit()

    # 1. Fail while writing gateway DB -> manager DB MUST roll back, keeping session_key intact.
    real_backfill = gw_mod._backfill_gateway_scheduled_targets
    failed_once = False

    def _fail_once(conn: Any, dialect: Any, ctx: Any) -> None:
        nonlocal failed_once
        if not failed_once:
            failed_once = True
            raise RuntimeError("simulated gateway DB write failure")
        real_backfill(conn, dialect, ctx)

    monkeypatch.setattr(gw_mod, "_backfill_gateway_scheduled_targets", _fail_once)
    with pytest.raises(RuntimeError, match="simulated gateway DB write failure"):
        upgrade_gateway_work(config, check_nats=False, now=NOW)
    assert not gateway_work_upgrade_done(config)

    with connect_sqlite(str(mgr_path), row_factory=sqlite3.Row) as conn:
        stored_sched = json.loads(
            conn.execute("SELECT schedule_json FROM scheduled_messages WHERE schedule_id = 'sched_fail_1'").fetchone()[0]
        )
        assert stored_sched["payload_meta"]["gateway_context"]["session_key"] == "signal:alice:fail_1"

    # 2. Retry succeeds: creates missing gateway DB, commits gateway_scheduled_targets, then commits manager DB.
    result = upgrade_gateway_work(config, check_nats=False, mark_nats_clean=True, now=NOW)
    assert result.already_done is False
    assert result.counts.scheduled_targets_backfilled == 1
    assert gateway_work_upgrade_done(config)
    assert gw_path.is_file()

    with connect_sqlite(str(gw_path), row_factory=sqlite3.Row) as conn:
        target = conn.execute(
            "SELECT session_key, conversation_id, owner_canonical_user_id FROM gateway_scheduled_targets "
            "WHERE scheduled_job_id = 'sched_fail_1'"
        ).fetchone()
        assert dict(target) == {
            "session_key": "signal:alice:fail_1",
            "conversation_id": "conv_fail_1",
            "owner_canonical_user_id": "alice",
        }
    with connect_sqlite(str(mgr_path), row_factory=sqlite3.Row) as conn:
        row = conn.execute(
            "SELECT schedule_json, delivery_ref FROM scheduled_messages WHERE schedule_id = 'sched_fail_1'"
        ).fetchone()
        assert row["delivery_ref"]
        assert "session_key" not in json.loads(row["schedule_json"])["payload_meta"]["gateway_context"]


def test_c66_mid_drain_failure_persists_pending_report_before_delete_and_recovers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """C66: Each set-aside message is persisted to pending report BEFORE delete_msg so mid-drain crash loses nothing."""

    import instance_upgrades.gateway_work as gw_mod

    config = _make_config(tmp_path)
    mgr_path = Path(config.manager_storage_settings.sqlite_path or "")
    mgr_path.parent.mkdir(parents=True, exist_ok=True)
    # Create an empty manager DB so AccessRepository can store the final notice.
    with connect_sqlite(str(mgr_path), row_factory=sqlite3.Row) as conn:
        conn.commit()

    work_stream = f"{TEAM.upper()}_WORK"
    fake_js = _FakeStreamJS(dlq_max_bytes=10 * 1024 * 1024)
    fake_js.add_work_msg(
        work_stream,
        1,
        f"{TEAM}.lead.work",
        json.dumps({"msg_content": {"message_class": "Task", "task_id": "t_mid_1", "task_type": "request"}}).encode(),
    )
    fake_js.add_work_msg(
        work_stream,
        2,
        f"{TEAM}.lead.work",
        json.dumps({"msg_content": {"message_class": "Task", "task_id": "t_mid_2", "task_type": "request"}}).encode(),
    )

    pending_path = config.layout.gateway_work_pending_report_path
    seen_before_delete: dict[int, str] = {}

    def _assert_persisted_before_delete(_stream: str, seq: int) -> None:
        # Pending report MUST already exist and name seq:<seq> BEFORE js.delete_msg removes it!
        assert pending_path.is_file(), f"pending report missing before deleting seq {seq}"
        text = pending_path.read_text(encoding="utf-8")
        assert f"seq:{seq}" in text
        seen_before_delete[seq] = text

    fake_js.before_delete_hook = _assert_persisted_before_delete
    fake_js.fail_delete_seq = 2

    async def _fake_drain_live(
        cfg: Any,
        *,
        now: datetime,
        on_issue_set_aside: Any = None,
        already_copied_seqs: frozenset[int] = frozenset(),
    ) -> tuple[int, int, int, list[GatewayWorkUpgradeIssue]]:
        return await drain_legacy_work_stream_with_host(
            js=fake_js,
            setter=DeadLetterSetter(_fake_live_host(fake_js)),
            team_id=str(cfg.manager.team_id),
            subject_prefix=str(cfg.transport.subject_prefix or cfg.manager.team_id),
            now=now,
            on_issue_set_aside=on_issue_set_aside,
            already_copied_seqs=already_copied_seqs,
        )

    monkeypatch.setattr(gw_mod, "_drain_legacy_work_stream_live", _fake_drain_live)

    # First run deletes seq 1 (after persisting seq:1 to pending report) and crashes on seq 2.
    with pytest.raises(RuntimeError, match="simulated NATS failure deleting seq 2"):
        upgrade_gateway_work(config, check_nats=True, now=NOW)
    assert 1 in seen_before_delete
    assert 2 in seen_before_delete
    assert 1 not in fake_js.streams[work_stream]  # already deleted before crash
    assert 2 in fake_js.streams[work_stream]  # still in stream
    assert has_pending_gateway_work_report(config)
    assert not gateway_work_upgrade_done(config)

    # Retry succeeds: seq 2 is set aside & deleted, and final Access Inbox notice contains BOTH seq:1 and seq:2!
    fake_js.fail_delete_seq = None
    result = upgrade_gateway_work(config, check_nats=True, now=NOW)
    assert result.already_done is False
    assert result.notice_stored is True
    assert not has_pending_gateway_work_report(config)
    assert gateway_work_upgrade_done(config)
    assert work_stream not in fake_js.streams
    assert result.counts.legacy_streams_deleted == 1

    notices = [
        n
        for n, _read in AccessRepository(config.manager_storage_settings).notices_for(
            TEAM, person_id="admin_1", roles=(PERSON_ROLE_ADMIN,)
        )
        if n.kind is AccessNoticeKind.GATEWAY_WORK_UPGRADE
    ]
    assert len(notices) == 1
    assert "t_mid_1" in notices[0].summary
    assert "t_mid_2" in notices[0].summary
    assert "seq:1" in notices[0].summary
    assert "seq:2" in notices[0].summary


@pytest.mark.asyncio
async def test_f4_f5_f6_f22_row_values_user_req_lead_consumers_and_automation_message(
    tmp_path: Path,
) -> None:
    """Verify F4 (_row_values on DatabaseRow), F5 (real 'user_req' envelopes on agent subject),
    F6 (mapper.durable_name(f'lead_{team_id}') across prefixes), and F22 (AutomationMessage cleanup)."""

    from instance_upgrades.gateway_work import (
        _delete_obsolete_lead_consumers,
        _legacy_durable_name,
        _row_values,
        legacy_work_stream_name,
    )
    from storage.postgres_connection import DatabaseRow

    # F4: _row_values extracts positional values from PostgreSQL DatabaseRow mappings (not column names).
    pg_row = DatabaseRow(["schedule_id", "payload_json"], ("sched_pg_1", '{"hello": "world"}'))
    assert _row_values(pg_row) == ("sched_pg_1", '{"hello": "world"}')
    assert _row_values({"a": 1, "b": 2}) == (1, 2)
    assert _row_values(("x", "y")) == ("x", "y")

    # F5: Real MessageEnvelope(RequesterType.USER_REQUESTER) serializes as "user_req" and classifies as moved.
    real_task = MessageEnvelope(
        msg_content=Task(task_id="t_real_u1", task_type=MessageMetaType.REQUEST, description="Do thing"),
        msg_header=MessageHeader(from_agent_id="gateway", to_routing_path="lead_1"),
        msg_meta=MessageMeta(requester_type=RequesterType.USER_REQUESTER),
    )
    assert json.loads(real_task.model_dump_json())["msg_meta"]["requester_type"] == "user_req"
    cls_t = classify_legacy_work_message(real_task.model_dump_json().encode("utf-8"))
    assert cls_t == "Task"

    real_answer = MessageEnvelope(
        msg_content=TaskQuery(
            task_query_id="q_real_u1",
            query_type=MessageMetaType.RESPONSE,
            parent_task_id="t_real_u1",
            message="Approved",
        ),
        msg_header=MessageHeader(from_agent_id="gateway", to_routing_path="lead_1"),
        msg_meta=MessageMeta(requester_type=RequesterType.USER_REQUESTER),
    )
    cls_q = classify_legacy_work_message(real_answer.model_dump_json().encode("utf-8"))
    assert cls_q == "TaskQuery"

    # F6: _delete_obsolete_lead_consumers deletes the legacy lead durable consumer across prefixes.
    from instance_upgrades.gateway_work import _legacy_prefix

    for prefix, team_id in (("ua", "team_1"), ("", "team_1"), ("prod.v1", "team-alpha")):
        effective_prefix = _legacy_prefix(team_id, prefix or None)
        actual_pre6a = _legacy_durable_name(f"{effective_prefix}_lead_{team_id}")
        js = _FakeStreamJS()
        work_stream = legacy_work_stream_name(team_id, subject_prefix=prefix or None)
        js.consumers[work_stream] = {actual_pre6a, "worker_keep"}
        deleted = await _delete_obsolete_lead_consumers(
            js, work_stream=work_stream, team_id=team_id, prefix=effective_prefix
        )
        assert deleted == 1
        assert js.consumers[work_stream] == {"worker_keep"}

    # F22: AutomationMessage is set aside from <prefix>_WORK and stripped from agent_deferred_messages.
    auto_bytes = json.dumps(
        {
            "msg_header": {"message_id": "msg_auto_1"},
            "msg_meta": {"requester_type": "agent_req"},
            "msg_content": {
                "message_class": "AutomationMessage",
                "automation_id": "auto_1",
                "automation_type": "signup",
                "payload": {},
            },
        }
    ).encode("utf-8")
    assert classify_legacy_work_message(auto_bytes) == "AutomationMessage"

    config = _make_config(tmp_path / "f22_auto")
    mgr_path = Path(config.manager_storage_settings.sqlite_path or "")
    mgr_path.parent.mkdir(parents=True, exist_ok=True)
    with connect_sqlite(str(mgr_path), row_factory=sqlite3.Row) as conn:
        conn.execute(
            "CREATE TABLE agent_deferred_messages ("
            "owner_agent_id TEXT PRIMARY KEY, team_id TEXT, messages_json TEXT, updated_at TEXT)"
        )
        keep_task = MessageEnvelope(
            msg_content=Task(task_id="t_keep_1", task_type=MessageMetaType.REQUEST, description="keep"),
            msg_header=MessageHeader(from_agent_id="worker_1", to_routing_path="lead_1"),
            msg_meta=MessageMeta(requester_type=RequesterType.AGENT_REQUESTER),
        ).model_dump(mode="json")
        deferred_list = [json.loads(auto_bytes.decode("utf-8")), keep_task]
        conn.execute(
            "INSERT INTO agent_deferred_messages(owner_agent_id, team_id, messages_json, updated_at) "
            "VALUES (?, ?, ?, ?)",
            ("lead_1", TEAM, json.dumps(deferred_list), NOW.isoformat()),
        )
        conn.commit()
    res = upgrade_gateway_work(config, check_nats=False, now=NOW)
    assert res.counts.deferred_messages_removed == 1
    with connect_sqlite(str(mgr_path), row_factory=sqlite3.Row) as conn:
        raw_kept = conn.execute(
            "SELECT messages_json FROM agent_deferred_messages WHERE owner_agent_id = ?",
            ("lead_1",),
        ).fetchone()[0]
    remaining = json.loads(raw_kept)
    assert len(remaining) == 1
    assert MessageEnvelope.model_validate(remaining[0]).msg_content.task_id == "t_keep_1"


def test_stage2_upgrade_from_step6a_instance_drains_forms_preserves_active_deferred_and_is_idempotent(
    tmp_path: Path,
) -> None:
    """Step 6b stage-2 upgrade (A5, C03): upgrades a stage-1 marker without re-running stage-1 DB
    conversions, infers raw form/setup/signup classes accurately, preserves active deferred
    SecureCredentialCollectionResult/ToolSetupResultV1/delegate rows, removes only retired
    SignupAutomationResult, and becomes idempotent at stage 2."""

    # 1. classify_legacy_work_message distinguishes all 6 classes without message_class using real fields.
    inferred_cases = [
        ({"credential_request_id": "cr1", "request_type": "request", "service_name": "GH"}, "SecureCredentialCollectionRequest"),
        ({"credential_request_id": "cr1", "status": "credential_stored"}, "SecureCredentialCollectionResult"),
        ({"credential_request_id": "cr1", "result_type": "response"}, "SecureCredentialCollectionResult"),
        ({"signup_request_id": "sr1", "signup_url": "https://ex.test"}, "SignupAutomationRequest"),
        ({"signup_request_id": "sr1", "status": "signup_failed"}, "SignupAutomationResult"),
        ({"setup_request_id": "ts1", "tool_id": "cli:gh", "kind": "sign_in", "owner": "person"}, "ToolSetupRequestV1"),
        ({"setup_request_id": "ts1", "status": "completed", "kind": "external_step"}, "ToolSetupResultV1"),
    ]
    for content, expected_cls in inferred_cases:
        raw = json.dumps({"msg_content": content}).encode("utf-8")
        assert classify_legacy_work_message(raw) == expected_cls

    # 2. Seed an already-upgraded step-6a instance (marker has team_id, NO "stage" key -> stage 1)
    #    with active deferred form/setup results + delegate requests + one retired SignupAutomationResult.
    config = _make_config(tmp_path / "stage1_to_2")
    config.layout.gateway_work_upgrade_path.parent.mkdir(parents=True, exist_ok=True)
    config.layout.gateway_work_upgrade_path.write_text(
        json.dumps({"team_id": TEAM, "upgraded_at": NOW.isoformat(), "version": "0.10.0"}),
        encoding="utf-8",
    )
    assert not gateway_work_upgrade_done(config)

    mgr_path = Path(config.manager_storage_settings.sqlite_path or "")
    mgr_path.parent.mkdir(parents=True, exist_ok=True)
    with connect_sqlite(str(mgr_path), row_factory=sqlite3.Row) as conn:
        conn.execute(
            "CREATE TABLE agent_deferred_messages ("
            "owner_agent_id TEXT PRIMARY KEY, team_id TEXT, messages_json TEXT, updated_at TEXT)"
        )
        # Seed a legacy-looking active_task_runtime row to prove stage-1 DB conversions are NOT re-run.
        conn.execute(
            "CREATE TABLE active_task_runtime ("
            "owner_agent_id TEXT PRIMARY KEY, team_id TEXT, runtime_state_json TEXT)"
        )
        conn.execute(
            "INSERT INTO active_task_runtime(owner_agent_id, team_id, runtime_state_json) VALUES (?, ?, ?)",
            ("lead_1", TEAM, json.dumps({"sentinel": "stage1_skipped"})),
        )
        deferred_items = [
            {
                "msg_header": {"message_id": "m_cred_res"},
                "msg_content": {
                    "message_class": "SecureCredentialCollectionResult",
                    "credential_request_id": "cr_keep_1",
                    "status": "credential_stored",
                    "credential_key": "gh_tok",
                    "service_name": "GitHub",
                    "parent_task_id": "t_1",
                },
            },
            {
                "msg_header": {"message_id": "m_setup_res"},
                "msg_content": {
                    "message_class": "ToolSetupResultV1",
                    "setup_request_id": "ts_keep_1",
                    "status": "completed",
                    "parent_task_id": "t_1",
                    "tool_id": "http:gitea",
                    "kind": "external_step",
                    "owner": "person",
                    "step_id": "create_token",
                },
            },
            {
                "msg_header": {"message_id": "m_del_cred_req", "from_agent_id": "worker_1"},
                "msg_meta": {"requester_type": "agent_req"},
                "msg_content": {
                    "message_class": "SecureCredentialCollectionRequest",
                    "credential_request_id": "cr_del_1",
                    "service_name": "GitHub",
                    "credential_key": "gh_tok",
                    "purpose": "API",
                },
            },
            {
                "msg_header": {"message_id": "m_del_signup_req", "from_agent_id": "worker_1"},
                "msg_meta": {"requester_type": "agent_req"},
                "msg_content": {
                    "message_class": "SignupAutomationRequest",
                    "signup_request_id": "sr_del_1",
                    "service_name": "Acme",
                    "signup_url": "https://acme.example",
                    "credential_key": "acme",
                },
            },
            {
                "msg_header": {"message_id": "m_retired_signup_res"},
                "msg_content": {
                    "message_class": "SignupAutomationResult",
                    "signup_request_id": "sr_retired_1",
                    "status": "signup_failed",
                    "credential_key": "acme",
                },
            },
        ]
        conn.execute(
            "INSERT INTO agent_deferred_messages(owner_agent_id, team_id, messages_json, updated_at) "
            "VALUES (?, ?, ?, ?)",
            ("lead_1", TEAM, json.dumps(deferred_items), NOW.isoformat()),
        )
        conn.commit()

    nats_drain_calls = 0

    def _fake_drain(_cfg: GatewayInstanceConfig, _now: datetime) -> tuple[int, int, int, list[GatewayWorkUpgradeIssue]]:
        nonlocal nats_drain_calls
        nats_drain_calls += 1
        return (
            1,
            0,
            2,
            [
                GatewayWorkUpgradeIssue(
                    category="queued_message_set_aside",
                    table=f"{TEAM.upper()}_WORK",
                    record_id="seq:42",
                    reason="upgrade_old_format",
                    detail="class=ToolSetupRequestV1, copy_id=0123456789abcdef",
                )
            ],
        )

    res = upgrade_gateway_work(config, drain_work_stream=_fake_drain, now=NOW)
    assert res.already_done is False
    assert nats_drain_calls == 1
    assert res.counts.queued_messages_set_aside == 1
    assert res.counts.deferred_messages_removed == 1
    assert res.counts.chat_contexts_converted == 0
    assert res.counts.expected_hosts_backfilled == 0
    assert res.notice_stored is True
    assert gateway_work_upgrade_done(config)
    marker = json.loads(config.layout.gateway_work_upgrade_path.read_text(encoding="utf-8"))
    assert marker["stage"] == CURRENT_UPGRADE_STAGE

    with connect_sqlite(str(mgr_path), row_factory=sqlite3.Row) as conn:
        kept = json.loads(
            conn.execute(
                "SELECT messages_json FROM agent_deferred_messages WHERE owner_agent_id = ?",
                ("lead_1",),
            ).fetchone()[0]
        )
    # C03: all 4 active/delegate entries preserved; only retired SignupAutomationResult removed!
    assert [item["msg_content"]["message_class"] for item in kept] == [
        "SecureCredentialCollectionResult",
        "ToolSetupResultV1",
        "SecureCredentialCollectionRequest",
        "SignupAutomationRequest",
    ]

    # Second run is a clean no-op at current stage.
    def _forbid_nats(_cfg: GatewayInstanceConfig, _now: datetime) -> tuple[int, int, int, list[GatewayWorkUpgradeIssue]]:
        raise AssertionError("current-stage marker must short-circuit before touching NATS")

    res2 = upgrade_gateway_work(config, drain_work_stream=_forbid_nats, now=NOW)
    assert res2.already_done is True

    # Stage 1 -> current stage with nothing to set aside or prune emits NO Access Inbox notice.
    # C15: a stage-1 marker alone (without expected-hosts.json or populated DB tables) must
    # still count as existing instance state so launch_headless schedules the NATS drain hook.
    clean_cfg = _make_config(tmp_path / "stage1_clean")
    clean_cfg.layout.gateway_work_upgrade_path.parent.mkdir(parents=True, exist_ok=True)
    clean_cfg.layout.gateway_work_upgrade_path.write_text(
        json.dumps({"team_id": TEAM, "upgraded_at": NOW.isoformat(), "version": "0.10.0"}),
        encoding="utf-8",
    )
    assert has_existing_instance_state(clean_cfg) is True
    assert _run_gateway_work_step(clean_cfg, clean_cfg.config_path, {}) is not None
    clean_res = upgrade_gateway_work(
        clean_cfg,
        drain_work_stream=lambda _c, _n: (0, 0, 0, []),
        now=NOW,
    )
    assert clean_res.already_done is False
    assert clean_res.had_legacy_data is False
    assert clean_res.notice_stored is False
    assert gateway_work_upgrade_done(clean_cfg)


@pytest.mark.postgres
def test_f4_gateway_work_upgrade_and_protocol1_repositories_postgres(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """F4 (EVA-01): real PostgreSQL end-to-end verification of upgrade gateway-work (every converted
    table + idempotency) and newly added PostgreSQL repository methods."""

    import os
    from datetime import timedelta
    from uuid import uuid4

    base_dsn = os.environ.get("LIVE_TEST_POSTGRES_DSN", "").strip()
    if not base_dsn:
        pytest.skip("LIVE_TEST_POSTGRES_DSN is not set")

    import psycopg

    from custom_messages.contracts.access_v2 import PersonStanding, TeamPersonV1
    from storage.blob_index_repository import BlobIndexRepository
    from storage.config import PostgresStorageSettings, StorageSettings
    from storage.gateway_state_repository import create_gateway_state_repository
    from storage.postgres_connection import connect_postgres
    from storage.protocol1_replay_ledger import ReplayAdmission, ReplayStatus

    schema = f"gw_work_upg_{uuid4().hex[:12]}"
    with psycopg.connect(base_dsn, autocommit=True) as admin:
        admin.execute(f'CREATE SCHEMA "{schema}"')
    sep = "&" if "?" in base_dsn else "?"
    dsn = f"{base_dsn}{sep}options=-csearch_path%3D{schema}"

    try:
        pg_settings = StorageSettings(backend="postgres", postgres=PostgresStorageSettings(dsn=dsn))
        monkeypatch.setenv("POSTGRES_DSN", dsn)
        config = _make_config(tmp_path / "pg_upgrade")
        config.state.storage.backend = "postgres"
        config.state.storage.postgres.dsn = dsn
        config.gateway.storage.backend = "postgres"
        config.gateway.storage.postgres.dsn = dsn
        config.save()

        ensure_delivery_ref_key(config.layout)
        refs = DeliveryRefs.load(config.layout, TEAM)
        expected_sess_ref = refs.ref("telegram:alice:pg_1")
        expected_sched_ref = refs.ref("telegram:alice:pg_sched_1")
        digest_hex = hashlib.sha256(b"pg-file-bytes").hexdigest()

        # Seed 0.9 tables directly in PostgreSQL.
        with connect_postgres(dsn) as conn:
            conn.execute(
                "CREATE TABLE active_task_runtime ("
                "owner_agent_id TEXT PRIMARY KEY, team_id TEXT, runtime_state_json TEXT)"
            )
            conn.execute(
                "CREATE TABLE active_task_runtime_records ("
                "owner_agent_id TEXT, section TEXT, record_id TEXT, payload_json TEXT, payload_digest TEXT, "
                "PRIMARY KEY (owner_agent_id, section, record_id))"
            )
            conn.execute(
                "CREATE TABLE retired_task_runtime ("
                "archive_id TEXT PRIMARY KEY, team_id TEXT, runtime_state_json TEXT, records_json TEXT)"
            )
            conn.execute(
                "CREATE TABLE agent_deferred_messages ("
                "owner_agent_id TEXT PRIMARY KEY, team_id TEXT, messages_json TEXT, updated_at TEXT)"
            )
            conn.execute(
                "CREATE TABLE scheduled_messages ("
                "schedule_id TEXT PRIMARY KEY, claim_team_id TEXT, payload_json TEXT, schedule_json TEXT, "
                "owner_canonical_user_id TEXT)"
            )
            conn.execute(
                "CREATE TABLE conversation_task_links ("
                "conversation_id TEXT, task_id TEXT, attachments_json TEXT, "
                "PRIMARY KEY (conversation_id, task_id))"
            )
            conn.execute(
                "CREATE TABLE person_held_rows ("
                "held_row_id TEXT PRIMARY KEY, team_id TEXT NOT NULL, person_id TEXT NOT NULL, "
                "position INTEGER NOT NULL, source_table TEXT NOT NULL, row_json TEXT NOT NULL, held_at TEXT NOT NULL)"
            )
            conn.execute(
                "CREATE TABLE pinned_memory_fact_events ("
                "event_id TEXT PRIMARY KEY, team_id TEXT, before_json TEXT, after_json TEXT)"
            )

            legacy_gw = {
                "canonical_user_id": "usr_alice",
                "session_key": "telegram:alice:pg_1",
                "channel_name": "telegram",
                "user_id": "tg-1",
                "chat_id": "42",
                "thread_id": "7",
            }
            legacy_att = {
                "attachment_id": "att_pg_1",
                "filename": "report.txt",
                "content_type": "text/plain",
                "kind": "document",
                "size_bytes": 13,
                "sha256": digest_hex,
                "storage_refs": [{"storage_type": "local", "path": "/tmp/report.txt"}],
            }
            conn.execute(
                "INSERT INTO active_task_runtime(owner_agent_id, team_id, runtime_state_json) VALUES (%s, %s, %s)",
                ("lead_pg", TEAM, json.dumps({"gateway_context": legacy_gw})),
            )
            conn.execute(
                "INSERT INTO active_task_runtime_records(owner_agent_id, section, record_id, payload_json, payload_digest) "
                "VALUES (%s, %s, %s, %s, %s)",
                ("lead_pg", "tasks", "t_pg_1", json.dumps({"gateway_context": legacy_gw}), "old"),
            )
            conn.execute(
                "INSERT INTO retired_task_runtime(archive_id, team_id, runtime_state_json, records_json) "
                "VALUES (%s, %s, %s, %s)",
                (
                    "arch_pg_1",
                    TEAM,
                    json.dumps({"gateway_context": legacy_gw}),
                    json.dumps([{"section": "tasks", "record_id": "t_old", "payload_json": json.dumps({"gateway_context": legacy_gw}), "payload_digest": "old"}]),
                ),
            )
            conn.execute(
                "INSERT INTO agent_deferred_messages(owner_agent_id, team_id, messages_json, updated_at) "
                "VALUES (%s, %s, %s, %s)",
                (
                    "lead_pg",
                    TEAM,
                    json.dumps(
                        [
                            {
                                "msg_header": {"message_id": "m_auto_pg"},
                                "msg_content": {"message_class": "AutomationMessage", "automation_id": "a1"},
                            },
                            {
                                "msg_header": {"message_id": "m_signup_res_pg"},
                                "msg_content": {
                                    "message_class": "SignupAutomationResult",
                                    "signup_request_id": "sr_pg_1",
                                    "status": "signup_failed",
                                    "credential_key": "k_1",
                                },
                            },
                            {
                                "msg_header": {"message_id": "m_cred_res_pg"},
                                "msg_content": {
                                    "message_class": "SecureCredentialCollectionResult",
                                    "credential_request_id": "cr_pg_1",
                                    "status": "credential_stored",
                                    "credential_key": "k_1",
                                    "service_name": "GitHub",
                                    "parent_task_id": "t_def_1",
                                },
                            },
                            {
                                "msg_header": {"message_id": "m_setup_res_pg"},
                                "msg_content": {
                                    "message_class": "ToolSetupResultV1",
                                    "setup_request_id": "ts_pg_1",
                                    "status": "completed",
                                    "parent_task_id": "t_def_1",
                                    "tool_id": "cli:github",
                                    "kind": "sign_in",
                                    "owner": "person",
                                },
                            },
                            {
                                "msg_header": {"message_id": "m_keep_pg"},
                                "msg_meta": {"gateway_context": legacy_gw},
                                "msg_content": {"message_class": "Task", "task_id": "t_def_1", "task_type": "request"},
                            },
                        ]
                    ),
                    NOW.isoformat(),
                ),
            )
            sched_doc = {
                "schedule_id": "sched_pg_1",
                "payload_meta": {
                    "conversation_id": "conv_pg_sched_1",
                    "gateway_context": {
                        "canonical_user_id": "usr_alice",
                        "session_key": "telegram:alice:pg_sched_1",
                        "channel_name": "telegram",
                        "chat_id": "99",
                    },
                },
            }
            conn.execute(
                "INSERT INTO scheduled_messages(schedule_id, claim_team_id, payload_json, schedule_json, owner_canonical_user_id) "
                "VALUES (%s, %s, %s, %s, %s)",
                ("sched_pg_1", TEAM, json.dumps({"task_id": "t_sched_pg"}), json.dumps(sched_doc), "usr_alice"),
            )
            conn.execute(
                "INSERT INTO conversation_task_links(conversation_id, task_id, attachments_json) VALUES (%s, %s, %s)",
                ("conv_pg_1", "t_pg_1", json.dumps([legacy_att])),
            )
            conn.execute(
                "INSERT INTO person_held_rows(held_row_id, team_id, person_id, position, source_table, row_json, held_at) "
                "VALUES (%s, %s, %s, %s, %s, %s, %s)",
                (
                    "hold_pg_1",
                    TEAM,
                    "usr_alice",
                    1,
                    "scheduled_messages",
                    json.dumps({"gateway_context": legacy_gw}),
                    NOW.isoformat(),
                ),
            )
            conn.execute(
                "INSERT INTO pinned_memory_fact_events(event_id, team_id, before_json, after_json) VALUES (%s, %s, %s, %s)",
                ("ev_pg_1", TEAM, json.dumps({"source_gateway_session_key": "telegram:alice:pg_1"}), json.dumps({"source_chat_id": "42"})),
            )
            conn.commit()

        # Run real PostgreSQL upgrade and verify EVERY table converted!
        result = upgrade_gateway_work(config, check_nats=False, mark_nats_clean=True, now=NOW)
        assert result.already_done is False
        assert result.counts.chat_contexts_converted >= 6
        assert result.counts.attachments_converted >= 1
        assert result.counts.deferred_messages_removed == 2
        assert result.counts.scheduled_targets_backfilled == 1

        with connect_postgres(dsn) as conn:
            active_doc = json.loads(
                conn.execute("SELECT runtime_state_json FROM active_task_runtime WHERE owner_agent_id = %s", ("lead_pg",)).fetchone()[0]
            )
            assert active_doc["gateway_context"]["delivery_ref"] == expected_sess_ref
            for field in LEGACY_CHAT_FIELDS:
                assert field not in active_doc["gateway_context"]

            rec_doc = json.loads(
                conn.execute("SELECT payload_json FROM active_task_runtime_records WHERE record_id = %s", ("t_pg_1",)).fetchone()[0]
            )
            assert rec_doc["gateway_context"]["delivery_ref"] == expected_sess_ref

            ret_row = conn.execute(
                "SELECT runtime_state_json, records_json FROM retired_task_runtime WHERE archive_id = %s", ("arch_pg_1",)
            ).fetchone()
            assert json.loads(ret_row[0])["gateway_context"]["delivery_ref"] == expected_sess_ref
            assert json.loads(json.loads(ret_row[1])[0]["payload_json"])["gateway_context"]["delivery_ref"] == expected_sess_ref

            def_list = json.loads(
                conn.execute("SELECT messages_json FROM agent_deferred_messages WHERE owner_agent_id = %s", ("lead_pg",)).fetchone()[0]
            )
            # C03: AutomationMessage and SignupAutomationResult removed; SecureCredentialCollectionResult,
            # ToolSetupResultV1, and Task stay intact!
            assert [item["msg_content"]["message_class"] for item in def_list] == [
                "SecureCredentialCollectionResult",
                "ToolSetupResultV1",
                "Task",
            ]
            assert def_list[2]["msg_meta"]["gateway_context"]["delivery_ref"] == expected_sess_ref

            sched_row = conn.execute(
                "SELECT schedule_json, delivery_ref FROM scheduled_messages WHERE schedule_id = %s", ("sched_pg_1",)
            ).fetchone()
            assert sched_row[1] == expected_sched_ref
            assert json.loads(sched_row[0])["payload_meta"]["gateway_context"]["delivery_ref"] == expected_sched_ref

            att_list = json.loads(
                conn.execute("SELECT attachments_json FROM conversation_task_links WHERE task_id = %s", ("t_pg_1",)).fetchone()[0]
            )
            assert att_list[0]["storage_refs"][0]["storage_type"] == "blob"

            held_doc = json.loads(
                conn.execute("SELECT row_json FROM person_held_rows WHERE held_row_id = %s", ("hold_pg_1",)).fetchone()[0]
            )
            assert held_doc["gateway_context"]["delivery_ref"] == expected_sess_ref

        # Second start is idempotent (marker is at stage 2).
        marker_doc = json.loads(config.layout.gateway_work_upgrade_path.read_text(encoding="utf-8"))
        assert marker_doc["stage"] == CURRENT_UPGRADE_STAGE
        second = upgrade_gateway_work(config, check_nats=False, now=NOW + timedelta(minutes=1))
        assert second.already_done is True

        # Stage-1 -> stage-2 upgrade on PostgreSQL: re-insert a retired SignupAutomationResult + active
        # ToolSetupResultV1, downgrade marker to stage 1 (no "stage" key), and verify stage-2 pass prunes
        # only SignupAutomationResult and advances marker to stage 2!
        config.layout.gateway_work_upgrade_path.write_text(
            json.dumps({"team_id": TEAM, "upgraded_at": NOW.isoformat(), "version": "0.10.0"}),
            encoding="utf-8",
        )
        assert not gateway_work_upgrade_done(config)
        with connect_postgres(dsn) as conn:
            conn.execute(
                "UPDATE agent_deferred_messages SET messages_json = %s WHERE owner_agent_id = %s",
                (
                    json.dumps(
                        [
                            {
                                "msg_header": {"message_id": "m_stage2_signup"},
                                "msg_content": {"signup_request_id": "sr_pg_2", "status": "signup_failed"},
                            },
                            {
                                "msg_header": {"message_id": "m_stage2_setup"},
                                "msg_content": {
                                    "message_class": "ToolSetupResultV1",
                                    "setup_request_id": "ts_pg_2",
                                    "status": "completed",
                                    "parent_task_id": "t_def_1",
                                    "tool_id": "http:gitea",
                                    "kind": "external_step",
                                    "owner": "person",
                                    "step_id": "create_token",
                                },
                            },
                        ]
                    ),
                    "lead_pg",
                ),
            )
            conn.commit()
        stage2_pg = upgrade_gateway_work(config, check_nats=False, mark_nats_clean=True, now=NOW + timedelta(minutes=2))
        assert stage2_pg.already_done is False
        assert stage2_pg.counts.deferred_messages_removed == 1
        assert gateway_work_upgrade_done(config)
        with connect_postgres(dsn) as conn:
            def_stage2 = json.loads(
                conn.execute("SELECT messages_json FROM agent_deferred_messages WHERE owner_agent_id = %s", ("lead_pg",)).fetchone()[0]
            )
            assert [item["msg_content"]["message_class"] for item in def_stage2] == ["ToolSetupResultV1"]

        # Stage-5 -> stage-7 upgrade on PostgreSQL: insert AccessRequestResolvedV1 + ScheduledMessage +
        # ControlInstruction + active protocol-1 Task, downgrade marker to stage 5, and verify stage-7
        # prunes AccessRequestResolvedV1, ScheduledMessage, and ControlInstruction with FOR UPDATE
        # while keeping active deferred Task intact!
        config.layout.gateway_work_upgrade_path.write_text(
            json.dumps({"team_id": TEAM, "stage": 5, "upgraded_at": NOW.isoformat(), "version": "0.10.0"}),
            encoding="utf-8",
        )
        assert not gateway_work_upgrade_done(config)
        with connect_postgres(dsn) as conn:
            conn.execute(
                "UPDATE agent_deferred_messages SET messages_json = %s WHERE owner_agent_id = %s",
                (
                    json.dumps(
                        [
                            {
                                "msg_header": {"message_id": "m_stage6_ar"},
                                "msg_content": {
                                    "message_class": "AccessRequestResolvedV1",
                                    "message_id": "m_stage6_ar",
                                    "team_id": TEAM,
                                    "request_id": "req_pg_6",
                                },
                            },
                            {
                                "msg_header": {"message_id": "m_stage7_sched"},
                                "msg_content": {
                                    "message_class": "ScheduledMessage",
                                    "schedule_id": "sched_pg_7",
                                },
                            },
                            {
                                "msg_header": {"message_id": "m_stage7_ctrl"},
                                "msg_content": {
                                    "message_class": "ControlInstruction",
                                    "instruction_type": "pause",
                                },
                            },
                            {
                                "msg_header": {"message_id": "m_keep_task"},
                                "msg_content": {
                                    "message_class": "Task",
                                    "task_id": "t_pg_keep",
                                    "task_type": "request",
                                },
                            },
                        ]
                    ),
                    "lead_pg",
                ),
            )
            conn.commit()
        stage7_pg = upgrade_gateway_work(config, check_nats=False, mark_nats_clean=True, now=NOW + timedelta(minutes=3))
        assert stage7_pg.already_done is False
        assert stage7_pg.counts.deferred_messages_removed == 3
        assert gateway_work_upgrade_done(config)
        assert json.loads(config.layout.gateway_work_upgrade_path.read_text(encoding="utf-8"))["stage"] == CURRENT_UPGRADE_STAGE
        with connect_postgres(dsn) as conn:
            def_stage7 = json.loads(
                conn.execute("SELECT messages_json FROM agent_deferred_messages WHERE owner_agent_id = %s", ("lead_pg",)).fetchone()[0]
            )
            assert [item["msg_header"]["message_id"] for item in def_stage7] == ["m_keep_task"]

        # Direct Stage-6 -> Stage-7 upgrade on PostgreSQL (TST-6): structural schedule_id-only
        # ScheduledMessage (without message_class) is pruned while active Task stays intact.
        config.layout.gateway_work_upgrade_path.write_text(
            json.dumps({"team_id": TEAM, "stage": 6, "upgraded_at": NOW.isoformat(), "version": "0.10.0"}),
            encoding="utf-8",
        )
        assert not gateway_work_upgrade_done(config)
        with connect_postgres(dsn) as conn:
            conn.execute(
                "UPDATE agent_deferred_messages SET messages_json = %s WHERE owner_agent_id = %s",
                (
                    json.dumps(
                        [
                            {
                                "msg_header": {"message_id": "m_stage7_struct_sched"},
                                "msg_content": {"schedule_id": "sched_pg_struct_only"},
                            },
                            {
                                "msg_header": {"message_id": "m_keep_task_s6"},
                                "msg_content": {
                                    "message_class": "Task",
                                    "task_id": "t_pg_keep_s6",
                                    "task_type": "request",
                                },
                            },
                        ]
                    ),
                    "lead_pg",
                ),
            )
            conn.commit()
        stage6_to_7_pg = upgrade_gateway_work(
            config, check_nats=False, mark_nats_clean=True, now=NOW + timedelta(minutes=4)
        )
        assert stage6_to_7_pg.already_done is False
        assert stage6_to_7_pg.counts.deferred_messages_removed == 1
        assert gateway_work_upgrade_done(config)
        with connect_postgres(dsn) as conn:
            def_s67 = json.loads(
                conn.execute("SELECT messages_json FROM agent_deferred_messages WHERE owner_agent_id = %s", ("lead_pg",)).fetchone()[0]
            )
            assert [item["msg_header"]["message_id"] for item in def_s67] == ["m_keep_task_s6"]

        # Verify newly added PostgreSQL repository methods directly on real PostgreSQL!
        # 1. GatewayStateRepository: gateway_scheduled_targets backfill + tool_setup step_id + pending departure refs.
        gw_repo = create_gateway_state_repository(pg_settings)
        from ua_kernel.gateway_domain.request_state import ToolSetupRecord

        gw_repo.record_tool_setup(
            ToolSetupRecord(
                setup_request_id="ts_pg_step_1",
                parent_task_id="t_pg_1",
                person_id="usr_alice",
                tool_id="http:gitea",
                kind="external_step",
                owner_kind="person",
                session_key="telegram:alice:pg_1",
                correlation_id="corr_pg_1",
                conversation_id="conv_pg_1",
                status="waiting",
                created_at=NOW.isoformat(),
                step_id="create_token",
            )
        )
        loaded_setup = gw_repo.get_tool_setup("ts_pg_step_1")
        assert loaded_setup is not None and loaded_setup.step_id == "create_token"
        sched_target = gw_repo.get_scheduled_target("sched_pg_1")
        assert sched_target is not None
        assert sched_target.session_key == "telegram:alice:pg_sched_1"
        assert len(gw_repo.list_scheduled_targets()) >= 1

        merged = gw_repo.record_pending_departure_refs(
            TEAM, "usr_departed", [expected_sess_ref], actor_person_id="admin_1"
        )
        assert merged == (expected_sess_ref,)
        assert gw_repo.get_pending_departure_refs(TEAM, "usr_departed") == (expected_sess_ref,)
        assert len(gw_repo.list_pending_departure_refs(TEAM)) == 1
        gw_repo.clear_pending_departure_refs(TEAM, "usr_departed")
        assert gw_repo.get_pending_departure_refs(TEAM, "usr_departed") == ()

        # 2. AccessRepository: protocol1_departed_delivery_refs lifecycle on PostgreSQL.
        access_repo = AccessRepository(pg_settings)
        access_repo.record_person(
            TeamPersonV1(
                person_ref="p-active1111111111111111",
                team_id=TEAM,
                person_id="usr_active",
                roles=(PERSON_ROLE_ADMIN,),
                standing=PersonStanding.ACTIVE,
                changed_at_utc=NOW,
            )
        )
        assert access_repo.record_departed_delivery_refs(
            TEAM, "usr_departed", [expected_sess_ref, "dr_extra_1"], recorded_at_utc=NOW
        ) == 2
        assert access_repo.list_departed_delivery_refs(TEAM, person_id="usr_departed") == frozenset(
            {expected_sess_ref, "dr_extra_1"}
        )
        assert access_repo.delete_departed_delivery_refs(TEAM, "usr_departed") == 2
        assert access_repo.list_departed_delivery_refs(TEAM, person_id="usr_departed") == frozenset()

        # 3. BlobIndexRepository on PostgreSQL.
        blob_repo = BlobIndexRepository(pg_settings)
        sha_b64 = canonical_sha256_b64url(digest_hex)
        blob_repo.register_owner(
            team_id=TEAM,
            sha256=sha_b64,
            owner_kind="request",
            owner_id="req_pg_1",
            person_ref="p-alice11111111111111111",
            size_bytes=13,
            registered_at_utc=NOW,
            expires_at_utc=NOW + timedelta(days=7),
        )
        admit_req = ReplayAdmission(
            receiver_scope=f"team_services:{TEAM}",
            installation="install_example",
            runtime="gateway-1",
            membership_epoch=1,
            message_id="msg_pg_req_1",
            kind="task.request",
            idempotency_key="ik_pg_req_1",
            frame_digest="dig_pg_req_1",
            admitted_at_utc=NOW,
            keep_until_utc=NOW + timedelta(days=7),
        )
        assert (
            blob_repo.record_request_task(
                TEAM,
                root_task_id="task_pg_root_1",
                request_id="req_pg_1",
                allowed_holder_role="lead",
                recorded_at_utc=NOW,
                replay_admission=admit_req,
            )
            is ReplayStatus.NEW
        )
        admit_res = ReplayAdmission(
            receiver_scope=f"team_services:{TEAM}",
            installation="install_example",
            runtime="lead-host-1",
            membership_epoch=1,
            message_id="msg_pg_res_1",
            kind="task.result",
            idempotency_key="ik_pg_res_1",
            frame_digest="dig_pg_res_1",
            admitted_at_utc=NOW,
            keep_until_utc=NOW + timedelta(days=7),
        )
        end_res = blob_repo.end_request_for_task(
            TEAM,
            root_task_id="task_pg_root_1",
            expires_at_utc=NOW + timedelta(days=14),
            sender_is_lead=True,
            sender_is_team_services=False,
            replay_admission=admit_res,
        )
        assert end_res.outcome == "updated"
        assert end_res.owners_updated == 1
        removal = blob_repo.remove_person_owners(
            TEAM,
            "p-alice11111111111111111",
            now_utc=NOW + timedelta(hours=2),
        )
        assert removal.owners_removed == 1
        assert removal.unowned_sha256s == (sha_b64,)
        pending_dels = blob_repo.list_pending_deletes(TEAM)
        assert len(pending_dels) == 1
        blob_repo.complete_pending_delete(TEAM, sha_b64)
        assert blob_repo.list_pending_deletes(TEAM) == ()

        # 4. ConversationRepository.apply_protocol1_delivery_receipt on PostgreSQL.
        from custom_agents.conversation_store import ConversationStore

        conv_schema = f"gw_conv_{uuid4().hex[:12]}"
        with psycopg.connect(base_dsn, autocommit=True) as admin:
            admin.execute(f'CREATE SCHEMA "{conv_schema}"')
        conv_dsn = f"{base_dsn}{sep}options=-csearch_path%3D{conv_schema}"
        try:
            conv_settings = StorageSettings(backend="postgres", postgres=PostgresStorageSettings(dsn=conv_dsn))
            conversations = ConversationStore(
                db_path=str(tmp_path / "unused_conv.db"),
                artifacts_dir=tmp_path / "conv_artifacts",
                storage_settings=conv_settings,
            )
            conversations.ensure_thread(
                conversation_id="conv_pg_rcpt_1",
                team_id=TEAM,
                owner_agent_id="lead",
                owner_agent_name="TeamLead",
                requester_name="Timer",
                requester_id="timer",
                root_task_id="task_pg_rcpt_1",
                owner_canonical_user_id="usr_alice",
            )
            conversations.append_turn(
                conversation_id="conv_pg_rcpt_1",
                task_id="task_pg_rcpt_1",
                followup_to_task_id=None,
                owner_agent_id="lead",
                owner_canonical_user_id="usr_alice",
                requester_name="Timer",
                requester_id="timer",
                requester_type=RequesterType.TIMER_REQUESTER.value,
                correlation_id="corr_pg_rcpt_1",
                delivery_mode="cron",
                delivery_state="pending_delivery",
                problem_text="Timer run",
                task_status="completed",
            )
            rcpt_admit = ReplayAdmission(
                receiver_scope=f"team_services:{TEAM}",
                installation="install_example",
                runtime="gateway-1",
                membership_epoch=1,
                message_id="msg_pg_rcpt_1",
                kind="delivery.receipt",
                idempotency_key="ik_pg_rcpt_1",
                frame_digest="dig_pg_rcpt_1",
                admitted_at_utc=NOW,
                keep_until_utc=NOW + timedelta(days=7),
            )
            updated_row, st1 = conversations._repository.apply_protocol1_delivery_receipt(
                task_id="task_pg_rcpt_1",
                conversation_id="conv_pg_rcpt_1",
                delivery_state="delivered",
                delivery_via="immediate",
                delivered_at=NOW.isoformat(),
                replay_admission=rcpt_admit,
            )
            assert st1 is ReplayStatus.NEW
            assert updated_row is not None
            assert updated_row["delivery_state"] == "delivered"
            assert updated_row["delivery_via"] == "immediate"
            _, st2 = conversations._repository.apply_protocol1_delivery_receipt(
                task_id="task_pg_rcpt_1",
                conversation_id="conv_pg_rcpt_1",
                delivery_state="delivered",
                delivery_via="immediate",
                delivered_at=NOW.isoformat(),
                replay_admission=rcpt_admit,
            )
            assert st2 is ReplayStatus.DUPLICATE
        finally:
            with psycopg.connect(base_dsn, autocommit=True) as admin:
                admin.execute(f'DROP SCHEMA IF EXISTS "{conv_schema}" CASCADE')
    finally:
        with psycopg.connect(base_dsn, autocommit=True) as admin:
            admin.execute(f'DROP SCHEMA IF EXISTS "{schema}" CASCADE')


def test_stage2_deferred_pruning_acquires_write_lock_sqlite_and_postgres_sql(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """F14 / CON-3: stage-2 deferred-message pruning uses BEGIN IMMEDIATE on SQLite and FOR UPDATE on PostgreSQL."""

    import sqlite3
    import threading
    from instance_upgrades import gateway_work
    from instance_upgrades.gateway_work import (
        GatewayWorkUpgradeCounts,
        _remove_stage2_obsolete_deferred_messages,
    )
    from storage.config import resolve_storage_settings

    db_path = tmp_path / "mgr_lock.db"
    settings = resolve_storage_settings({"backend": "sqlite", "sqlite": {"path": str(db_path)}})
    with sqlite3.connect(str(db_path)) as conn:
        conn.execute(
            """
            CREATE TABLE agent_deferred_messages (
                owner_agent_id TEXT PRIMARY KEY,
                owner_agent_name TEXT,
                team_id TEXT,
                owner_named_agent_type TEXT,
                messages_json TEXT NOT NULL,
                updated_at TEXT
            )
            """
        )
        retired = {
            "msg_header": {"message_id": "old-signup-1", "from_agent_id": "gateway"},
            "msg_meta": {"requester_type": "user_req"},
            "msg_content": {
                "message_class": "SignupAutomationResult",
                "signup_request_id": "sig_1",
                "status": "signup_completed",
                "credential_key": "svc.key",
                "service_name": "Svc",
                "parent_task_id": "t_1",
            },
        }
        conn.execute(
            "INSERT INTO agent_deferred_messages VALUES (?, ?, ?, ?, ?, ?)",
            ("lead-1", "Lead", TEAM, "TeamArchitect", json.dumps([retired]), NOW.isoformat()),
        )
        conn.commit()

    # Verify SQLite issues BEGIN IMMEDIATE before reading agent_deferred_messages,
    # blocking a concurrent writer until the prune commits so no lost update occurs.
    executed_sql: list[str] = []
    real_open = gateway_work._open_connection_if_exists

    class _TracingConn:
        def __init__(self, inner: sqlite3.Connection) -> None:
            self._inner = inner

        def __enter__(self):
            self._inner.__enter__()
            return self

        def __exit__(self, *args):
            return self._inner.__exit__(*args)

        def execute(self, sql: str, *args, **kwargs):
            executed_sql.append(sql.strip())
            return self._inner.execute(sql, *args, **kwargs)

        def commit(self):
            return self._inner.commit()

        def rollback(self):
            return self._inner.rollback()

    def _wrapped_open(storage):
        opener = real_open(storage)
        if opener is None:
            return None
        return lambda: _TracingConn(opener())

    monkeypatch.setattr(gateway_work, "_open_connection_if_exists", _wrapped_open)
    counts = GatewayWorkUpgradeCounts()
    issues = _remove_stage2_obsolete_deferred_messages(
        settings,
        team_id=TEAM,
        counts=counts,
        persist_issues=lambda _i: None,
    )
    assert counts.deferred_messages_removed == 1
    assert len(issues) == 1
    assert "BEGIN IMMEDIATE" in executed_sql
    begin_idx = executed_sql.index("BEGIN IMMEDIATE")
    select_idx = next(i for i, sql in enumerate(executed_sql) if "FROM agent_deferred_messages" in sql)
    assert begin_idx < select_idx

    # Also verify a concurrent SQLite writer holding BEGIN IMMEDIATE serializes with pruning (no lost update).
    with sqlite3.connect(str(db_path)) as conn:
        conn.execute(
            "UPDATE agent_deferred_messages SET messages_json = ? WHERE owner_agent_id = ?",
            (json.dumps([retired]), "lead-1"),
        )
        conn.commit()
    monkeypatch.setattr(gateway_work, "_open_connection_if_exists", real_open)
    writer_locked = threading.Event()
    release_writer = threading.Event()

    def _concurrent_writer() -> None:
        wconn = sqlite3.connect(str(db_path), timeout=5.0, isolation_level=None)
        try:
            wconn.execute("BEGIN IMMEDIATE")
            writer_locked.set()
            release_writer.wait(timeout=2.0)
            row = wconn.execute(
                "SELECT messages_json FROM agent_deferred_messages WHERE owner_agent_id = ?",
                ("lead-1",),
            ).fetchone()
            items = json.loads(row[0])
            items.append({"msg_header": {"message_id": "new-p1-result-2"}, "msg_content": {"message_class": "Task"}})
            wconn.execute(
                "UPDATE agent_deferred_messages SET messages_json = ? WHERE owner_agent_id = ?",
                (json.dumps(items), "lead-1"),
            )
            wconn.execute("COMMIT")
        finally:
            wconn.close()

    t = threading.Thread(target=_concurrent_writer)
    t.start()
    assert writer_locked.wait(timeout=2.0)
    threading.Timer(0.1, release_writer.set).start()
    counts2 = GatewayWorkUpgradeCounts()
    _remove_stage2_obsolete_deferred_messages(
        settings,
        team_id=TEAM,
        counts=counts2,
        persist_issues=lambda _i: None,
    )
    t.join(timeout=5.0)
    with sqlite3.connect(str(db_path)) as conn:
        remaining = json.loads(
            conn.execute(
                "SELECT messages_json FROM agent_deferred_messages WHERE owner_agent_id = ?",
                ("lead-1",),
            ).fetchone()[0]
        )
    assert [item["msg_header"]["message_id"] for item in remaining] == ["new-p1-result-2"]

    # Verify PostgreSQL path appends FOR UPDATE to the SELECT statement.
    pg_sql: list[str] = []

    class _FakePgCursor:
        def __init__(self, rows):
            self._rows = rows

        def fetchone(self):
            return self._rows[0] if self._rows else None

        def fetchall(self):
            return self._rows

    class _FakePgConn:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def execute(self, sql: str, params=()):
            del params
            pg_sql.append(sql.strip())
            if "information_schema" in sql or "to_regclass" in sql:
                return _FakePgCursor([(True,)])
            return _FakePgCursor([])

        def commit(self):
            return None

        def rollback(self):
            return None

    pg_settings = resolve_storage_settings(
        {"backend": "postgres", "postgres": {"dsn": "postgresql://u:p@localhost:5432/db"}}
    )
    monkeypatch.setattr(gateway_work, "_open_connection_if_exists", lambda _s: (lambda: _FakePgConn()))
    _remove_stage2_obsolete_deferred_messages(
        pg_settings,
        team_id=TEAM,
        counts=GatewayWorkUpgradeCounts(),
        persist_issues=lambda _i: None,
    )
    assert any("FROM agent_deferred_messages" in sql and "FOR UPDATE" in sql for sql in pg_sql)



def test_stage3_upgrade_from_step6b_stage2_instance_drains_step7a_legacy_work_and_is_idempotent(
    tmp_path: Path,
) -> None:
    """F17 / C23: Upgrading from stage 2 runs the stage-3/4 drain and writes CURRENT_UPGRADE_STAGE."""

    assert CURRENT_UPGRADE_STAGE == 7
    config = _make_config(tmp_path / "stage2_to_3")
    marker_path = config.layout.gateway_work_upgrade_path
    marker_path.parent.mkdir(parents=True, exist_ok=True)
    marker_path.write_text(
        json.dumps({"team_id": TEAM, "stage": 2, "upgraded_at": NOW.isoformat(), "version": "0.10.0"}),
        encoding="utf-8",
    )
    assert gateway_work_upgrade_done(config) is False

    drain_calls = 0

    def _fake_drain(_cfg: GatewayInstanceConfig, _now: datetime) -> tuple[int, int, int, list[GatewayWorkUpgradeIssue]]:
        nonlocal drain_calls
        drain_calls += 1
        return (
            2,
            0,
            2,
            [
                GatewayWorkUpgradeIssue(
                    category="queued_message_set_aside",
                    table=f"{TEAM.upper()}_WORK",
                    record_id="seq:77",
                    reason="upgrade_old_format",
                    detail="class=SecureCredentialCollectionRequest, copy_id=abcdef0123456789",
                )
            ],
        )

    res = upgrade_gateway_work(config, drain_work_stream=_fake_drain, now=NOW)
    assert res.already_done is False
    assert drain_calls == 1
    assert res.counts.queued_messages_set_aside == 2
    assert res.counts.legacy_streams_deleted == 2
    assert res.counts.deferred_messages_removed == 0
    assert res.counts.chat_contexts_converted == 0
    assert res.counts.expected_hosts_backfilled == 0
    assert gateway_work_upgrade_done(config) is True
    marker = json.loads(marker_path.read_text(encoding="utf-8"))
    assert marker["stage"] == CURRENT_UPGRADE_STAGE

    # Second run is a clean idempotent no-op at the current stage.
    def _forbid_nats(_cfg: GatewayInstanceConfig, _now: datetime) -> tuple[int, int, int, list[GatewayWorkUpgradeIssue]]:
        raise AssertionError("current-stage marker must short-circuit before touching NATS")

    res2 = upgrade_gateway_work(config, drain_work_stream=_forbid_nats, now=NOW)
    assert res2.already_done is True


def test_stage4_upgrade_from_stage3_converts_handbacks_records_invalid_settled_issue_and_drops_runtime_custody(
    tmp_path: Path,
) -> None:
    """C23 + A4: Upgrading from stage 3 to stage 4:
    1. Drains WorkerTaskHandbackV1 via _MOVED_ALWAYS_CLASSES.
    2. Converts valid legacy WorkerTaskHandbackV1 rows in worker_task_handbacks.
    3. Records a plain-language GatewayWorkUpgradeIssue for an invalid settled historical row
       without failing the upgrade, while failing loudly if an unsettled ('received') row is corrupt.
    4. Migrates legacy runtime_task_custody rows into team_services_task_custody and drops runtime_task_custody.
    5. Is strictly idempotent on re-run."""

    from storage.team_custody_repository import TeamCustodyRepository
    from storage.worker_handback_repository import WorkerHandbackRepository

    assert CURRENT_UPGRADE_STAGE == 7

    config = _make_config(tmp_path / "stage3_to_4")
    marker_path = config.layout.gateway_work_upgrade_path
    marker_path.parent.mkdir(parents=True, exist_ok=True)
    marker_path.write_text(
        json.dumps({"team_id": TEAM, "stage": 3, "upgraded_at": NOW.isoformat(), "version": "0.10.0"}),
        encoding="utf-8",
    )
    assert gateway_work_upgrade_done(config) is False

    storage = config.manager_storage_settings
    WorkerHandbackRepository(storage)
    db_path = Path(str(storage.sqlite_path))
    valid_legacy = {
        "schema_version": 1,
        "message_class": "WorkerTaskHandbackV1",
        "handback_id": "hb_stage4_valid",
        "team_id": TEAM,
        "worker_agent_id": "worker_legacy_over_32_characters_for_stage4_upgrade_test",
        "worker_named_agent_type": "Researcher",
        "evidence": {
            "launch_id": "launch_stage4_1",
            "lease_lost_at_utc": NOW.isoformat(),
            "reason": "stale_launch_lease",
            "recent_scheduler_errors": [],
            "cause": "launch_lease_lost",
        },
        "handed_back": {
            "task_id": "task_stage4_valid",
            "disposition": "not_started",
            "prior_state": "accepted",
            "task": {
                "message_class": "Task",
                "task_id": "task_stage4_valid",
                "task_type": "request",
                "problem_statement": "Legacy task",
            },
            "header": {"from_agent_id": "lead_1"},
            "meta": {},
            "schedule_id": None,
            "dispatched_actions": [],
        },
    }
    now_iso = NOW.isoformat()
    with sqlite3.connect(str(db_path)) as conn:
        conn.execute(
            "INSERT INTO worker_task_handbacks(handback_id,team_id,task_id,worker_agent_id,"
            "disposition,status,received_at,updated_at,payload_json) VALUES (?,?,?,?,?,?,?,?,?)",
            (
                "hb_stage4_valid", TEAM, "task_stage4_valid", valid_legacy["worker_agent_id"],
                "not_started", "redispatched", now_iso, now_iso, json.dumps(valid_legacy),
            ),
        )
        conn.execute(
            "INSERT INTO worker_task_handbacks(handback_id,team_id,task_id,worker_agent_id,"
            "disposition,status,received_at,updated_at,payload_json) VALUES (?,?,?,?,?,?,?,?,?)",
            (
                "hb_stage4_bad_settled", TEAM, "task_stage4_bad", "worker_old",
                "interrupted", "superseded", now_iso, now_iso, "{not-valid-json",
            ),
        )
        conn.execute(
            """CREATE TABLE IF NOT EXISTS runtime_task_custody (
                team_id TEXT NOT NULL,
                task_id TEXT NOT NULL,
                holder_agent_id TEXT NOT NULL,
                holder_named_agent_type TEXT,
                claimed_at TEXT NOT NULL,
                PRIMARY KEY (team_id, task_id)
            )"""
        )
        conn.execute(
            "INSERT INTO runtime_task_custody(team_id,task_id,holder_agent_id,holder_named_agent_type,claimed_at) "
            "VALUES (?,?,?,?,?)",
            (TEAM, "task_legacy_custody_s4", "worker_legacy", "Researcher", now_iso),
        )
        conn.execute(
            """CREATE TABLE IF NOT EXISTS agent_deferred_messages (
                owner_agent_id TEXT PRIMARY KEY,
                owner_agent_name TEXT,
                team_id TEXT,
                owner_named_agent_type TEXT,
                messages_json TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )"""
        )
        conn.execute(
            "INSERT INTO agent_deferred_messages(owner_agent_id,owner_agent_name,team_id,"
            "owner_named_agent_type,messages_json,updated_at) VALUES (?,?,?,?,?,?)",
            (
                "lead_1",
                "Lead",
                TEAM,
                "TeamArchitect",
                json.dumps([
                    {
                        "msg_header": {"message_id": "def_hb_s4_1", "from_agent_id": "worker_old"},
                        "msg_content": {"message_class": "WorkerTaskHandbackV1", "handback_id": "hb_def_1"},
                    }
                ]),
                now_iso,
            ),
        )
        conn.commit()

    drain_calls = 0

    def _fake_drain(_cfg: GatewayInstanceConfig, _now: datetime) -> tuple[int, int, int, list[GatewayWorkUpgradeIssue]]:
        nonlocal drain_calls
        drain_calls += 1
        return (
            1,
            0,
            2,
            [
                GatewayWorkUpgradeIssue(
                    category="queued_message_set_aside",
                    table=f"{TEAM.upper()}_WORK",
                    record_id="seq:91",
                    reason="upgrade_old_format",
                    detail="class=WorkerTaskHandbackV1, copy_id=1234567890abcdef",
                )
            ],
        )

    res = upgrade_gateway_work(config, drain_work_stream=_fake_drain, now=NOW)
    assert res.already_done is False
    assert drain_calls == 1
    assert res.counts.queued_messages_set_aside == 1
    assert res.counts.worker_handbacks_converted == 1
    assert res.counts.deferred_messages_removed == 1
    assert any(
        issue.category == "invalid_settled_handback" and issue.record_id == "hb_stage4_bad_settled"
        for issue in res.issues
    )
    assert gateway_work_upgrade_done(config) is True
    assert json.loads(marker_path.read_text(encoding="utf-8"))["stage"] == CURRENT_UPGRADE_STAGE

    with sqlite3.connect(str(db_path)) as conn:
        migrated_payload = json.loads(
            conn.execute(
                "SELECT payload_json FROM worker_task_handbacks WHERE handback_id = 'hb_stage4_valid'"
            ).fetchone()[0]
        )
        assert "message_class" not in migrated_payload
        assert (
            conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='runtime_task_custody'"
            ).fetchone()
            is None
        )
    loaded = WorkerHandbackRepository(storage).list_for_task(TEAM, "task_stage4_valid")
    assert len(loaded) == 1
    migrated_custody = TeamCustodyRepository(storage).get(TEAM, "task_legacy_custody_s4")
    assert migrated_custody is not None and migrated_custody.holder_agent_id == "worker_legacy"

    def _forbid(_cfg: GatewayInstanceConfig, _now: datetime) -> tuple[int, int, int, list[GatewayWorkUpgradeIssue]]:
        raise AssertionError("current-stage marker must short-circuit")

    assert upgrade_gateway_work(config, drain_work_stream=_forbid, now=NOW).already_done is True

    # Unsettled ('received') corrupt handback MUST fail the upgrade loudly.
    bad_cfg = _make_config(tmp_path / "stage3_to_4_unsettled_corrupt")
    bad_marker = bad_cfg.layout.gateway_work_upgrade_path
    bad_marker.parent.mkdir(parents=True, exist_ok=True)
    bad_marker.write_text(
        json.dumps({"team_id": TEAM, "stage": 3, "upgraded_at": NOW.isoformat(), "version": "0.10.0"}),
        encoding="utf-8",
    )
    bad_storage = bad_cfg.manager_storage_settings
    WorkerHandbackRepository(bad_storage)
    with sqlite3.connect(str(bad_storage.sqlite_path)) as conn:
        conn.execute(
            "INSERT INTO worker_task_handbacks(handback_id,team_id,task_id,worker_agent_id,"
            "disposition,status,received_at,updated_at,payload_json) VALUES (?,?,?,?,?,?,?,?,?)",
            (
                "hb_stage4_bad_received", TEAM, "task_stage4_bad_r", "worker_old",
                "interrupted", "received", now_iso, now_iso, "{corrupt-unsettled",
            ),
        )
        conn.commit()
    with pytest.raises(RuntimeError, match="Unsettled handback row hb_stage4_bad_received"):
        upgrade_gateway_work(bad_cfg, drain_work_stream=lambda _c, _n: (0, 0, 0, []), now=NOW)


def test_stage5_upgrade_from_stage4_drains_step8_work_and_obsolete_deferred_messages(
    tmp_path: Path,
) -> None:
    """Upgrading from Stage 4 to Stage 7 drains Step 8, Step 9, and Step 10 moved classes from
    agent_deferred_messages while keeping active protocol 1 Task entries untouched, and is idempotent."""

    assert CURRENT_UPGRADE_STAGE == 7

    config = _make_config(tmp_path / "stage4_to_7")
    marker_path = config.layout.gateway_work_upgrade_path
    marker_path.parent.mkdir(parents=True, exist_ok=True)
    marker_path.write_text(
        json.dumps({"team_id": TEAM, "stage": 4, "upgraded_at": NOW.isoformat(), "version": "0.10.0"}),
        encoding="utf-8",
    )
    assert gateway_work_upgrade_done(config) is False

    mgr_path = Path(str(config.manager_storage_settings.sqlite_path))
    mgr_path.parent.mkdir(parents=True, exist_ok=True)
    deferred_rows = [
        {"msg_header": {"message_id": "m_cmd"}, "msg_meta": {}, "msg_content": {"message_class": "ManagerRuntimeWorkCommand", "action": "cancel", "scope": "user"}},
        {"msg_header": {"message_id": "m_standing"}, "msg_meta": {}, "msg_content": {"message_class": "PersonStandingCommandV1", "person_id": "alice", "standing": "disabled"}},
        {"msg_header": {"message_id": "m_prog"}, "msg_meta": {}, "msg_content": {"message_class": "TaskProgressStatus", "status_type": "request"}},
        {"msg_header": {"message_id": "m_stat"}, "msg_meta": {}, "msg_content": {"message_class": "TaskStatus", "status_type": "request", "task_id": "t1"}},
        {"msg_header": {"message_id": "m_steer"}, "msg_meta": {}, "msg_content": {"message_class": "TaskSteering", "steering_type": "status", "target_task_id": "t1"}},
        {"msg_header": {"message_id": "m_step9"}, "msg_meta": {}, "msg_content": {"message_class": "AccessRequestResolvedV1", "request_id": "req_drop"}},
        {"msg_header": {"message_id": "m_step10"}, "msg_meta": {}, "msg_content": {"message_class": "ScheduledMessage", "schedule_id": "sched_drop"}},
        # Active protocol 1 Task deferred entry must be preserved!
        {"msg_header": {"message_id": "m_keep_task"}, "msg_meta": {}, "msg_content": {"message_class": "Task", "task_id": "t_keep", "task_type": "request"}},
    ]
    with connect_sqlite(str(mgr_path)) as conn:
        conn.execute(
            """CREATE TABLE agent_deferred_messages (
                owner_agent_id TEXT PRIMARY KEY, owner_agent_name TEXT, team_id TEXT,
                owner_named_agent_type TEXT, messages_json TEXT NOT NULL, updated_at TEXT
            )"""
        )
        conn.execute(
            "INSERT INTO agent_deferred_messages VALUES (?, ?, ?, ?, ?, ?)",
            ("lead_1", "Lead", TEAM, "TeamArchitect", canonical_json(deferred_rows), NOW.isoformat()),
        )

    drain_calls = 0

    def _fake_drain(_cfg: GatewayInstanceConfig, _now: datetime) -> tuple[int, int, int, list[GatewayWorkUpgradeIssue]]:
        nonlocal drain_calls
        drain_calls += 1
        return (7, 0, 2, [])

    res = upgrade_gateway_work(config, drain_work_stream=_fake_drain, now=NOW)
    assert res.already_done is False
    assert drain_calls == 1
    assert res.counts.queued_messages_set_aside == 7
    assert res.counts.legacy_streams_deleted == 2
    assert res.counts.deferred_messages_removed == 7
    assert res.notice_stored is True
    assert gateway_work_upgrade_done(config) is True
    assert json.loads(marker_path.read_text(encoding="utf-8"))["stage"] == CURRENT_UPGRADE_STAGE

    notices = [
        n
        for n, _read in AccessRepository(config.manager_storage_settings).notices_for(
            TEAM, person_id="admin_1", roles=(PERSON_ROLE_ADMIN,)
        )
        if n.kind is AccessNoticeKind.GATEWAY_WORK_UPGRADE
    ]
    assert len(notices) == 1
    notice_body = notices[0].summary
    for moved_cls in (
        "ManagerRuntimeWorkCommand",
        "PersonStandingCommandV1",
        "TaskProgressStatus",
        "TaskStatus",
        "TaskSteering",
        "AccessRequestResolvedV1",
        "ScheduledMessage",
    ):
        assert moved_cls in notice_body

    with connect_sqlite(str(mgr_path)) as conn:
        remaining = json.loads(
            conn.execute("SELECT messages_json FROM agent_deferred_messages WHERE owner_agent_id = 'lead_1'").fetchone()[0]
        )
    assert [item["msg_header"]["message_id"] for item in remaining] == ["m_keep_task"]

    # Idempotent no-op at Stage 7.
    res2 = upgrade_gateway_work(
        config,
        drain_work_stream=lambda _c, _n: (_ for _ in ()).throw(AssertionError("must not run at stage 7")),
        now=NOW,
    )
    assert res2.already_done is True


def test_stage6_upgrade_from_stage5_and_from_0_9_prunes_chat_free_access_request_resolved(
    tmp_path: Path,
) -> None:
    """Step 9 & 10 (Stage 7, C03/C06): both Stage-5->7 and 0.9->Stage-7 upgrades prune chat-field-free
    AccessRequestResolvedV1 and ScheduledMessage deferred rows while preserving active delegated Task."""

    # 1. Stage 5 -> Stage 7 incremental upgrade.
    cfg_s5 = _make_config(tmp_path / "stage5_to_7")
    marker_s5 = cfg_s5.layout.gateway_work_upgrade_path
    marker_s5.parent.mkdir(parents=True, exist_ok=True)
    marker_s5.write_text(
        json.dumps({"team_id": TEAM, "stage": 5, "upgraded_at": NOW.isoformat(), "version": "0.10.0"}),
        encoding="utf-8",
    )
    assert gateway_work_upgrade_done(cfg_s5) is False

    mgr_s5 = Path(str(cfg_s5.manager_storage_settings.sqlite_path))
    mgr_s5.parent.mkdir(parents=True, exist_ok=True)
    deferred_s5 = [
        {
            "msg_header": {"message_id": "m_ar_1"},
            "msg_meta": {},
            "msg_content": {"message_class": "AccessRequestResolvedV1", "request_id": "req_1", "team_id": TEAM},
        },
        {
            "msg_header": {"message_id": "m_sched_1"},
            "msg_meta": {},
            "msg_content": {"message_class": "ScheduledMessage", "schedule_id": "sched_1"},
        },
        {
            "msg_header": {"message_id": "m_delegated_1"},
            "msg_meta": {"requester_type": "agent_req"},
            "msg_content": {
                "message_class": "Task",
                "task_id": "t_sub_1",
                "parent_task_id": "t_root_1",
                "task_type": "request",
            },
        },
    ]
    with connect_sqlite(str(mgr_s5)) as conn:
        conn.execute(
            """CREATE TABLE agent_deferred_messages (
                owner_agent_id TEXT PRIMARY KEY, owner_agent_name TEXT, team_id TEXT,
                owner_named_agent_type TEXT, messages_json TEXT NOT NULL, updated_at TEXT
            )"""
        )
        conn.execute(
            "INSERT INTO agent_deferred_messages VALUES (?, ?, ?, ?, ?, ?)",
            ("lead_1", "Lead", TEAM, "TeamArchitect", canonical_json(deferred_s5), NOW.isoformat()),
        )

    res_s5 = upgrade_gateway_work(cfg_s5, drain_work_stream=lambda _c, _n: (1, 0, 2, []), now=NOW)
    assert res_s5.already_done is False
    assert res_s5.counts.queued_messages_set_aside == 1
    assert res_s5.counts.legacy_streams_deleted == 2
    assert res_s5.counts.deferred_messages_removed == 2
    assert res_s5.notice_stored is True
    assert json.loads(marker_s5.read_text(encoding="utf-8"))["stage"] == CURRENT_UPGRADE_STAGE
    with connect_sqlite(str(mgr_s5)) as conn:
        kept_s5 = json.loads(
            conn.execute("SELECT messages_json FROM agent_deferred_messages WHERE owner_agent_id = 'lead_1'").fetchone()[0]
        )
    assert [item["msg_header"]["message_id"] for item in kept_s5] == ["m_delegated_1"]

    # F12 (TST-4): Verify admin-only GATEWAY_WORK_UPGRADE notice stored in AccessRepository for Stage 5 -> 7.
    s5_access_repo = AccessRepository(cfg_s5.manager_storage_settings)
    s5_admin_notices = [n for n, _read in s5_access_repo.notices_for(TEAM, person_id="admin-1", roles=(PERSON_ROLE_ADMIN,))]
    s5_upgrade_notices = [n for n in s5_admin_notices if n.kind is AccessNoticeKind.GATEWAY_WORK_UPGRADE]
    assert len(s5_upgrade_notices) == 1
    assert "m_ar_1" in s5_upgrade_notices[0].summary
    assert "m_sched_1" in s5_upgrade_notices[0].summary
    assert s5_upgrade_notices[0].recipient_roles == (PERSON_ROLE_ADMIN,)
    assert [
        n
        for n, _read in s5_access_repo.notices_for(TEAM, person_id="member-1", roles=("member",))
        if n.kind is AccessNoticeKind.GATEWAY_WORK_UPGRADE
    ] == []

    # 2. C06/C03: 0.9 (prior_stage=0) -> Stage 7 with chat-field-free AccessRequestResolvedV1 and
    #    structural (no message_class) ScheduledMessage rows!
    cfg_09 = _make_config(tmp_path / "from_0_9_to_7")
    mgr_09 = Path(str(cfg_09.manager_storage_settings.sqlite_path))
    mgr_09.parent.mkdir(parents=True, exist_ok=True)
    chat_free_row = [
        {
            "msg_header": {"message_id": "m_09_ar"},
            "msg_meta": {},
            "msg_content": {
                "schema_version": 1,
                "message_class": "AccessRequestResolvedV1",
                "message_id": "m_09_ar",
                "team_id": TEAM,
                "request_id": "req_09_only",
            },
        },
        {
            "msg_header": {"message_id": "m_09_sched"},
            "msg_meta": {},
            "msg_content": {"schedule_id": "sched_09_structural"},
        },
        {
            "msg_header": {"message_id": "m_09_delegated"},
            "msg_meta": {"requester_type": "agent_req"},
            "msg_content": {
                "message_class": "Task",
                "task_id": "t_sub_09",
                "parent_task_id": "t_root_09",
                "task_type": "request",
            },
        },
    ]
    with connect_sqlite(str(mgr_09)) as conn:
        conn.execute(
            """CREATE TABLE agent_deferred_messages (
                owner_agent_id TEXT PRIMARY KEY, owner_agent_name TEXT, team_id TEXT,
                owner_named_agent_type TEXT, messages_json TEXT NOT NULL, updated_at TEXT
            )"""
        )
        conn.execute(
            "INSERT INTO agent_deferred_messages VALUES (?, ?, ?, ?, ?, ?)",
            ("worker_1", "Worker", TEAM, "Researcher", canonical_json(chat_free_row), NOW.isoformat()),
        )

    res_09 = upgrade_gateway_work(cfg_09, check_nats=False, now=NOW)
    assert res_09.already_done is False
    assert res_09.counts.deferred_messages_removed == 2
    assert res_09.notice_stored is True
    assert any(issue.reason == "obsolete_wrapper_AccessRequestResolvedV1" for issue in res_09.issues)
    assert any(issue.reason == "obsolete_wrapper_ScheduledMessage" for issue in res_09.issues)
    with connect_sqlite(str(mgr_09)) as conn:
        kept_09 = json.loads(
            conn.execute("SELECT messages_json FROM agent_deferred_messages WHERE owner_agent_id = 'worker_1'").fetchone()[0]
        )
    assert [item["msg_header"]["message_id"] for item in kept_09] == ["m_09_delegated"]

    # F12 (TST-4): Verify admin-only GATEWAY_WORK_UPGRADE notice stored in AccessRepository for 0.9 -> Stage 6.
    s09_access_repo = AccessRepository(cfg_09.manager_storage_settings)
    s09_admin_notices = [n for n, _read in s09_access_repo.notices_for(TEAM, person_id="admin-1", roles=(PERSON_ROLE_ADMIN,))]
    s09_upgrade_notices = [n for n in s09_admin_notices if n.kind is AccessNoticeKind.GATEWAY_WORK_UPGRADE]
    assert len(s09_upgrade_notices) == 1
    assert "m_09_ar" in s09_upgrade_notices[0].summary
    assert s09_upgrade_notices[0].recipient_roles == (PERSON_ROLE_ADMIN,)
    assert [
        n
        for n, _read in s09_access_repo.notices_for(TEAM, person_id="member-1", roles=("member",))
        if n.kind is AccessNoticeKind.GATEWAY_WORK_UPGRADE
    ] == []


def test_stage5_and_stage6_deferred_cleanup_uses_postgres_for_update_and_rolls_back(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """F12 (TST-1) / C06: real SQLite post-UPDATE BaseException rollback and non-empty PG FOR UPDATE + rollback."""

    from instance_upgrades import gateway_work
    from instance_upgrades.gateway_work import (
        _STAGE5_OBSOLETE_DEFERRED_CLASSES,
        _STAGE6_OBSOLETE_DEFERRED_CLASSES,
        _STAGE7_OBSOLETE_DEFERRED_CLASSES,
        GatewayWorkUpgradeCounts,
        _remove_obsolete_deferred_messages,
    )
    from storage.config import SqliteStorageSettings, StorageSettings, resolve_storage_settings

    # 1. Real SQLite post-UPDATE BaseException rollback test: persist_issues raises KeyboardInterrupt
    #    AFTER UPDATE agent_deferred_messages has executed; verify row is completely unchanged on a fresh conn.
    sqlite_db = tmp_path / "stage6_rollback.db"
    initial_messages = [
        {
            "msg_header": {"message_id": "m_rb_ar"},
            "msg_meta": {},
            "msg_content": {"message_class": "AccessRequestResolvedV1", "request_id": "req_rb", "team_id": TEAM},
        },
        {
            "msg_header": {"message_id": "m_rb_sched"},
            "msg_meta": {},
            "msg_content": {"message_class": "ScheduledMessage", "schedule_id": "sched_rb"},
        },
    ]
    initial_json = canonical_json(initial_messages)
    with connect_sqlite(str(sqlite_db)) as conn:
        conn.execute(
            """CREATE TABLE agent_deferred_messages (
                owner_agent_id TEXT PRIMARY KEY, owner_agent_name TEXT, team_id TEXT,
                owner_named_agent_type TEXT, messages_json TEXT NOT NULL, updated_at TEXT
            )"""
        )
        conn.execute(
            "INSERT INTO agent_deferred_messages VALUES (?, ?, ?, ?, ?, ?)",
            ("lead_rb", "Lead", TEAM, "TeamArchitect", initial_json, NOW.isoformat()),
        )
        conn.commit()

    sqlite_settings = StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(sqlite_db)))
    persist_seen: list[int] = []

    def _interrupt_after_update(issues: Any) -> None:
        persist_seen.append(len(issues))
        raise KeyboardInterrupt("simulated interrupt after UPDATE")

    with pytest.raises(KeyboardInterrupt, match="simulated interrupt after UPDATE"):
        _remove_obsolete_deferred_messages(
            sqlite_settings,
            team_id=TEAM,
            counts=GatewayWorkUpgradeCounts(),
            persist_issues=_interrupt_after_update,
            obsolete_classes=_STAGE6_OBSOLETE_DEFERRED_CLASSES,
            stage_label="stage-6",
        )
    assert persist_seen == [1], "persist_issues must have been reached after pruning and UPDATE"
    with connect_sqlite(str(sqlite_db)) as fresh_conn:
        after_json = fresh_conn.execute(
            "SELECT messages_json FROM agent_deferred_messages WHERE owner_agent_id = 'lead_rb'"
        ).fetchone()[0]
    assert after_json == initial_json, "rolled-back SQLite transaction must leave original row intact"

    # 2. Non-empty PostgreSQL stub test verifying ORDER BY owner_agent_id FOR UPDATE, UPDATE, and rollback
    #    when persist_issues raises BaseException after UPDATE.
    pg_sql: list[str] = []
    rollbacks = 0
    commits = 0

    class _FakePgCursor:
        def __init__(self, rows: list[Any]):
            self._rows = rows

        def fetchone(self) -> Any:
            return self._rows[0] if self._rows else None

        def fetchall(self) -> list[Any]:
            return self._rows

    pg_row = ("lead_pg", initial_json)

    class _FakePgConn:
        def __enter__(self) -> "_FakePgConn":
            return self

        def __exit__(self, *args: Any) -> bool:
            return False

        def execute(self, sql: str, params: Any = ()) -> _FakePgCursor:
            del params
            pg_sql.append(sql.strip())
            if "information_schema" in sql or "to_regclass" in sql:
                return _FakePgCursor([(True,)])
            if "SELECT owner_agent_id" in sql:
                return _FakePgCursor([pg_row])
            return _FakePgCursor([])

        def commit(self) -> None:
            nonlocal commits
            commits += 1

        def rollback(self) -> None:
            nonlocal rollbacks
            rollbacks += 1

    pg_settings = resolve_storage_settings(
        {"backend": "postgres", "postgres": {"dsn": "postgresql://u:p@localhost:5432/db"}}
    )
    monkeypatch.setattr(gateway_work, "_open_connection_if_exists", lambda _s: (lambda: _FakePgConn()))
    for classes, label in (
        (_STAGE5_OBSOLETE_DEFERRED_CLASSES, "stage-5"),
        (_STAGE6_OBSOLETE_DEFERRED_CLASSES, "stage-6"),
        (_STAGE7_OBSOLETE_DEFERRED_CLASSES, "stage-7"),
    ):
        pg_sql.clear()
        _remove_obsolete_deferred_messages(
            pg_settings,
            team_id=TEAM,
            counts=GatewayWorkUpgradeCounts(),
            persist_issues=lambda _i: None,
            obsolete_classes=classes,
            stage_label=label,
        )
        assert any("FROM agent_deferred_messages" in sql and "FOR UPDATE" in sql for sql in pg_sql)
    assert any("UPDATE agent_deferred_messages" in sql for sql in pg_sql)

    pg_sql.clear()
    commits_before = commits
    with pytest.raises(KeyboardInterrupt):
        _remove_obsolete_deferred_messages(
            pg_settings,
            team_id=TEAM,
            counts=GatewayWorkUpgradeCounts(),
            persist_issues=_interrupt_after_update,
            obsolete_classes=_STAGE7_OBSOLETE_DEFERRED_CLASSES,
            stage_label="stage-7",
        )
    assert any("FROM agent_deferred_messages" in sql and "FOR UPDATE" in sql for sql in pg_sql)
    assert any("UPDATE agent_deferred_messages" in sql for sql in pg_sql)
    assert rollbacks == 1
    assert commits == commits_before


@pytest.mark.asyncio
async def test_stage7_deletes_standalone_dead_letter_or_empty_work_without_joining_host(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """C04/A3: Stage 7 deletes <prefix>_DEAD_LETTER even when <prefix>_WORK is absent,
    deletes empty <prefix>_WORK + <prefix>_DEAD_LETTER without joining MessageHost,
    and returns zeros when neither stream exists."""

    from custom_transport.protocol1 import host_runtime
    from instance_upgrades import gateway_work as gw_mod
    from instance_upgrades.gateway_work import (
        _drain_legacy_work_stream_live,
        legacy_dead_letter_stream_name,
        legacy_work_stream_name,
    )

    work_stream = legacy_work_stream_name(TEAM, None)
    dlq_stream = legacy_dead_letter_stream_name(TEAM, None)

    def _forbid_host_init(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("MessageHost must not join when <prefix>_WORK has no messages to set aside")

    monkeypatch.setattr(host_runtime, "MessageHost", _forbid_host_init)

    async def _run_live(fake_js: _FakeStreamJS) -> tuple[int, int, int, list[GatewayWorkUpgradeIssue]]:
        from custom_transport.protocol1.nats_operator import ensure_bundled_nats_operator_keys

        cfg = _make_config(tmp_path / f"live_{id(fake_js)}")
        cfg.transport.nats_servers = ["nats://127.0.0.1:4222"]
        ensure_bundled_nats_operator_keys(cfg.layout)

        class _StubAdapter:
            def __init__(self, **_kwargs: Any) -> None:
                self.nats_connection = SimpleNamespace(jetstream=lambda: fake_js)

            async def connect(self) -> None:
                return None

            async def close(self) -> None:
                return None

        monkeypatch.setattr("custom_transport.nats_adapter.NatsTransportAdapter", _StubAdapter)
        return await _drain_legacy_work_stream_live(cfg, now=NOW)

    # 1. Standalone <prefix>_DEAD_LETTER only (work stream absent).
    js_dlq_only = _FakeStreamJS()
    js_dlq_only.add_empty_stream(dlq_stream)
    res1 = await _run_live(js_dlq_only)
    assert res1 == (0, 0, 1, [])
    assert js_dlq_only.deleted_streams == [dlq_stream]
    assert dlq_stream not in js_dlq_only.streams

    # 2. Both <prefix>_WORK (empty) and <prefix>_DEAD_LETTER present.
    js_both_empty = _FakeStreamJS()
    js_both_empty.add_empty_stream(work_stream)
    js_both_empty.add_empty_stream(dlq_stream)
    res2 = await _run_live(js_both_empty)
    assert res2 == (0, 0, 2, [])
    assert js_both_empty.deleted_streams == [work_stream, dlq_stream]
    assert work_stream not in js_both_empty.streams
    assert dlq_stream not in js_both_empty.streams

    # 3. Neither stream present.
    js_neither = _FakeStreamJS()
    res3 = await _run_live(js_neither)
    assert res3 == (0, 0, 0, [])
    assert js_neither.deleted_streams == []

    # Direct drain_legacy_work_stream_with_host also handles DLQ-only cleanly.
    js_direct_dlq = _FakeStreamJS()
    js_direct_dlq.add_empty_stream(dlq_stream)
    res4 = await drain_legacy_work_stream_with_host(
        js=js_direct_dlq,
        setter=DeadLetterSetter(_fake_live_host(js_direct_dlq)),
        team_id=TEAM,
        subject_prefix=None,
        now=NOW,
    )
    assert res4 == (0, 0, 1, [])
    assert js_direct_dlq.deleted_streams == [dlq_stream]
    assert gw_mod.CURRENT_UPGRADE_STAGE == 7


def test_stage7_upgrade_from_stage6_prunes_all_remaining_legacy_deferred_classes_and_records_stream_deletions(
    tmp_path: Path,
) -> None:
    """C03/C04/A3: Stage 6 -> Stage 7 prunes every Stage-7 legacy deferred class (including structural
    ScheduledMessage without message_class), keeps active protocol 1 Task/TaskQuery rows intact,
    propagates legacy_streams_deleted into GatewayWorkUpgradeCounts.as_dict(), and is idempotent."""

    config = _make_config(tmp_path / "stage6_to_7")
    marker_path = config.layout.gateway_work_upgrade_path
    marker_path.parent.mkdir(parents=True, exist_ok=True)
    marker_path.write_text(
        json.dumps({"team_id": TEAM, "stage": 6, "upgraded_at": NOW.isoformat(), "version": "0.10.0"}),
        encoding="utf-8",
    )
    assert gateway_work_upgrade_done(config) is False

    mgr_path = Path(str(config.manager_storage_settings.sqlite_path))
    mgr_path.parent.mkdir(parents=True, exist_ok=True)
    deferred_rows = [
        {"msg_header": {"message_id": "m_ctrl"}, "msg_meta": {}, "msg_content": {"message_class": "ControlInstruction"}},
        {"msg_header": {"message_id": "m_sched_cls"}, "msg_meta": {}, "msg_content": {"message_class": "ScheduledMessage", "schedule_id": "s1"}},
        {"msg_header": {"message_id": "m_sched_struct"}, "msg_meta": {}, "msg_content": {"schedule_id": "s2"}},
        {"msg_header": {"message_id": "m_ret"}, "msg_meta": {}, "msg_content": {"message_class": "RetiredGatewayCommand", "command_id": "c1"}},
        {"msg_header": {"message_id": "m_mem"}, "msg_meta": {}, "msg_content": {"message_class": "ManagerMemoryCommand", "command_id": "c2"}},
        {"msg_header": {"message_id": "m_know"}, "msg_meta": {}, "msg_content": {"message_class": "ManagerKnowledgeCommand", "command_id": "c3"}},
        {"msg_header": {"message_id": "m_top"}, "msg_meta": {}, "msg_content": {"message_class": "ManagerTopicCommand", "command_id": "c4"}},
        {"msg_header": {"message_id": "m_msch"}, "msg_meta": {}, "msg_content": {"message_class": "ManagerScheduleCommand", "command_id": "c5"}},
        # Active protocol 1 deferred rows stay intact:
        {"msg_header": {"message_id": "m_keep_task"}, "msg_meta": {}, "msg_content": {"message_class": "Task", "task_id": "t_keep", "task_type": "request"}},
        {"msg_header": {"message_id": "m_keep_query"}, "msg_meta": {}, "msg_content": {"message_class": "TaskQuery", "task_query_id": "q_keep", "query_type": "request"}},
    ]
    with connect_sqlite(str(mgr_path)) as conn:
        conn.execute(
            """CREATE TABLE agent_deferred_messages (
                owner_agent_id TEXT PRIMARY KEY, owner_agent_name TEXT, team_id TEXT,
                owner_named_agent_type TEXT, messages_json TEXT NOT NULL, updated_at TEXT
            )"""
        )
        conn.execute(
            "INSERT INTO agent_deferred_messages VALUES (?, ?, ?, ?, ?, ?)",
            ("lead_1", "Lead", TEAM, "TeamArchitect", canonical_json(deferred_rows), NOW.isoformat()),
        )

    res = upgrade_gateway_work(config, drain_work_stream=lambda _c, _n: (0, 0, 2, []), now=NOW)
    assert res.already_done is False
    assert res.had_legacy_data is True
    assert res.counts.deferred_messages_removed == 8
    assert res.counts.legacy_streams_deleted == 2
    assert res.counts.as_dict()["legacy_streams_deleted"] == 2
    assert gateway_work_upgrade_done(config) is True
    assert json.loads(marker_path.read_text(encoding="utf-8"))["stage"] == 7

    with connect_sqlite(str(mgr_path)) as conn:
        remaining = json.loads(
            conn.execute("SELECT messages_json FROM agent_deferred_messages WHERE owner_agent_id = 'lead_1'").fetchone()[0]
        )
    assert [item["msg_header"]["message_id"] for item in remaining] == ["m_keep_task", "m_keep_query"]

    # Repeat run at Stage 7 is strictly idempotent.
    res2 = upgrade_gateway_work(
        config,
        drain_work_stream=lambda _c, _n: (_ for _ in ()).throw(AssertionError("must not run at stage 7")),
        now=NOW,
    )
    assert res2.already_done is True


def test_cli_upgrade_gateway_work_reports_legacy_streams_deleted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """C12: assistant_cli _upgrade_gateway_work prints legacy_streams_deleted when only empty streams were deleted."""
    import argparse

    import assistant_cli
    from instance_upgrades import gateway_work as gw_upgrade

    config = _make_config(tmp_path / "cli_streams_only")
    marker_path = config.layout.gateway_work_upgrade_path
    marker_path.parent.mkdir(parents=True, exist_ok=True)
    marker_path.write_text(
        json.dumps({"team_id": TEAM, "stage": 6, "upgraded_at": NOW.isoformat(), "version": "0.10.0"}),
        encoding="utf-8",
    )

    async def _fake_drain_live(*_args: Any, **_kwargs: Any) -> tuple[int, int, int, list[GatewayWorkUpgradeIssue]]:
        return (0, 0, 2, [])

    monkeypatch.setattr(gw_upgrade, "_drain_legacy_work_stream_live", _fake_drain_live)

    assistant_cli._upgrade_gateway_work(argparse.Namespace(config=str(config.config_path), skip_nats=False))
    captured = capsys.readouterr()
    assert "deleted 2 legacy stream(s)." in captured.out


@pytest.mark.asyncio
async def test_f1_stage7_sanitizes_untrusted_message_class_nesting_subject_and_pending_report(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """F1 (SEC-1, SEC-2, SEC-3, F-03): untrusted message_class, deep JSON nesting, oversized payloads,
    and invalid legacy subjects never leak text or crash Stage-7 drain; pending_path stays on disk
    when notice_stored is False."""
    from instance_upgrades import gateway_work as gw_mod

    # SEC-1: Free-text, multiline, or oversized message_class never leaks into class label.
    secret_payload = json.dumps(
        {"msg_content": {"message_class": "Secret personal SSN 123-45-6789\nInjected line"}}
    ).encode("utf-8")
    assert classify_legacy_work_message(secret_payload) == "unknown"

    oversized_payload = json.dumps({"msg_content": {"message_class": "A" * 600_000}}).encode("utf-8")
    assert classify_legacy_work_message(oversized_payload) == "unreadable"

    # SEC-2: Deeply nested JSON (exceeding byte cap or raising RecursionError) is classified safely as "unreadable".
    deep_payload = b'{"a":' * 100_000 + b"1" + b"}" * 100_000
    assert classify_legacy_work_message(deep_payload) == "unreadable"

    def _raise_recursion(*_args: Any, **_kwargs: Any) -> Any:
        raise RecursionError("maximum recursion depth exceeded")

    with monkeypatch.context() as mp:
        mp.setattr("custom_transport.protocol1.dead_letters.json.loads", _raise_recursion)
        assert classify_legacy_work_message(b'{"a": 1}') == "unreadable"

    # SEC-3: Arbitrary non-conforming legacy subject (invalid chars / >16 segments) is sanitized
    # so DeadLetterSetter.set_aside -> build_dlq_notice_body succeeds without ValidationError.
    work_stream = f"{TEAM.upper()}_WORK"
    js = _FakeStreamJS(dlq_max_bytes=10 * 1024 * 1024)
    bad_subject = f"{TEAM}.bad/char$subject." + ".".join(f"s{i}" for i in range(20))
    js.add_work_msg(work_stream, 1, bad_subject, secret_payload)
    set_aside, _del_c, del_s, issues = await drain_legacy_work_stream_with_host(
        js=js,
        setter=DeadLetterSetter(_fake_live_host(js)),
        team_id=TEAM,
        subject_prefix=TEAM,
        now=NOW,
    )
    assert set_aside == 1
    assert del_s == 1
    assert len(issues) == 1
    assert "Secret personal SSN" not in issues[0].detail
    assert "class=unknown" in issues[0].detail
    notice_publishes = [p for subj, p, _h in js.published if ".dlq.notice." in subj]
    assert len(notice_publishes) == 1
    notice_frame = json.loads(notice_publishes[0].decode("utf-8"))
    assert notice_frame["body"]["original"]["subject"] == f"{TEAM}.invalid_legacy_subject"

    # F-03: pending_path is NOT unlinked if _report_issues returns False (e.g. manager_storage is None).
    config = _make_config(tmp_path / "pending_guard")
    pending_path = config.layout.gateway_work_pending_report_path
    gw_mod._write_pending_report(
        pending_path,
        team_id=TEAM,
        issues=[
            GatewayWorkUpgradeIssue(
                category="queued_message_set_aside",
                table=work_stream,
                record_id="seq:1",
                reason="upgrade_old_format",
                detail="class=Task, copy_id=abc",
            )
        ],
        now=NOW,
    )
    gw_mod._write_marker(
        config.layout.gateway_work_upgrade_path,
        team_id=TEAM,
        counts=gw_mod.GatewayWorkUpgradeCounts(),
        now=NOW,
        nats_checked=True,
    )
    orig_resolve = gw_mod._resolve_storages
    try:
        gw_mod._resolve_storages = lambda *_a, **_kw: (None, None)  # type: ignore[assignment]
        res = upgrade_gateway_work(config, check_nats=False, now=NOW)
    finally:
        gw_mod._resolve_storages = orig_resolve
    assert res.notice_stored is False
    assert pending_path.is_file(), "pending_path must stay on disk when notice_stored is False"


def test_f4_mid_drain_retry_does_not_double_count_already_copied_seq_in_dlq_room(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """F4 (CON-5): On retry after a crash between set_aside and delete_msg, _check_dlq_room does not
    double-count sequences already recorded in pending_report, and _jetstream_delete_message ignores NotFoundError."""
    import asyncio

    from instance_upgrades import gateway_work as gw_mod

    config = _make_config(tmp_path / "tight_retry")
    work_stream = f"{TEAM.upper()}_WORK"
    payload = b"X" * 50_000
    # 60 KB DLQ limit: fits one 50 KB copy + 4 KB overhead (~54 KB) once, but NOT twice!
    fake_js = _FakeStreamJS(dlq_max_bytes=60_000, dlq_used_bytes=0)
    fake_js.add_work_msg(work_stream, 7, f"{TEAM}.agent.lead_1.work", payload)
    fake_js.fail_delete_seq = 7

    async def _fake_drain_live(
        cfg: Any,
        *,
        now: datetime,
        on_issue_set_aside: Any = None,
        already_copied_seqs: frozenset[int] = frozenset(),
    ) -> tuple[int, int, int, list[GatewayWorkUpgradeIssue]]:
        return await drain_legacy_work_stream_with_host(
            js=fake_js,
            setter=DeadLetterSetter(_fake_live_host(fake_js)),
            team_id=str(cfg.manager.team_id),
            subject_prefix=str(cfg.transport.subject_prefix or cfg.manager.team_id),
            now=now,
            on_issue_set_aside=on_issue_set_aside,
            already_copied_seqs=already_copied_seqs,
        )

    monkeypatch.setattr(gw_mod, "_drain_legacy_work_stream_live", _fake_drain_live)

    # First run writes the copy into UA1_DLQ (using ~52 KB of 60 KB), persists seq:7 to pending_report,
    # and crashes right before delete_msg(7).
    with pytest.raises(RuntimeError, match="simulated NATS failure deleting seq 7"):
        upgrade_gateway_work(config, check_nats=True, now=NOW)
    assert fake_js.dlq_used_bytes > 50_000

    # Retry succeeds without raising DeadLetterRoomInsufficientError because seq:7 is already copied!
    fake_js.fail_delete_seq = None
    res = upgrade_gateway_work(config, check_nats=True, now=NOW)
    assert res.already_done is False
    assert res.counts.queued_messages_set_aside == 1
    assert res.counts.legacy_streams_deleted == 1
    assert gateway_work_upgrade_done(config)

    # Deleting an already-expired sequence ignores NotFoundError cleanly.
    asyncio.run(gw_mod._jetstream_delete_message(fake_js, work_stream, 999))


@pytest.mark.asyncio
async def test_a4_c05_temporary_legacy_nats_connect_polls_quietly_and_fails_fast(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A4 + C05: _connect_temporary_legacy_nats waits on the server's own startup log markers
    and uses a quiet startup error_cb so initial refusal emits zero ERROR/ConnectionRefusedError
    tracebacks, while failing fast on early exit (including port-taken) or deadline expiry."""

    import asyncio
    import logging
    import socket
    from instance_upgrades import gateway_work as gw_mod

    # 1. Early exit with port-already-in-use reports address-in-use even if another socket holds the port.
    log_taken = tmp_path / "taken.log"
    log_taken.write_text(
        "[4242] 2026/12/11 01:00:00.000 [FTL] Error listening on port: 127.0.0.1:50057, "
        "listen tcp 127.0.0.1:50057: bind: address already in use\n",
        encoding="utf-8",
    )
    proc_taken = SimpleNamespace(pid=4242, returncode=1, poll=lambda: 1)
    with pytest.raises(RuntimeError, match="address 127.0.0.1:50057 is already in use"):
        await gw_mod._connect_temporary_legacy_nats(
            proc=proc_taken,
            port=50057,
            token="tok",
            log_path=log_taken,
            timeout_seconds=5.0,
            poll_interval_seconds=0.01,
        )

    # 2. Early exit with generic error fails fast with exit code and log tail.
    log_exit = tmp_path / "exit.log"
    log_exit.write_text("bad config syntax on line 1\n", encoding="utf-8")
    proc_exit = SimpleNamespace(pid=4343, returncode=2, poll=lambda: 2)
    with pytest.raises(RuntimeError, match=r"exited early \(code=2\): bad config syntax on line 1"):
        await gw_mod._connect_temporary_legacy_nats(
            proc=proc_exit,
            port=50058,
            token="tok",
            log_path=log_exit,
            timeout_seconds=5.0,
            poll_interval_seconds=0.01,
        )

    # 3. Never becomes ready -> times out cleanly at deadline with bounded log tail and zero ERROR logs (F4).
    log_slow = tmp_path / "slow.log"
    log_slow.write_text("[4444] Starting nats-server\n", encoding="utf-8")
    proc_slow = SimpleNamespace(pid=4444, returncode=None, poll=lambda: None)
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        with pytest.raises(RuntimeError, match=r"did not become ready in time: \[4444\] Starting nats-server"):
            await gw_mod._connect_temporary_legacy_nats(
                proc=proc_slow,
                port=50059,
                token="tok",
                log_path=log_slow,
                timeout_seconds=0.08,
                poll_interval_seconds=0.01,
            )
    assert not any(r.levelno >= logging.ERROR for r in caplog.records)

    # 4. Log readiness appears, and even when real nats.connect hits ConnectionRefusedError on an
    # unused port until deadline, quiet startup error_cb emits ZERO ERROR / ConnectionRefusedError tracebacks!
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        unused_port = int(sock.getsockname()[1])

    log_ready = tmp_path / "ready_refuse.log"
    log_ready.write_text(
        f"[4545] Listening for client connections on 127.0.0.1:{unused_port}\n"
        "[4545] Server is ready\n",
        encoding="utf-8",
    )
    proc_ready = SimpleNamespace(pid=4545, returncode=None, poll=lambda: None)
    caplog.clear()
    with caplog.at_level(logging.ERROR):
        with pytest.raises(RuntimeError, match="did not accept connections"):
            await gw_mod._connect_temporary_legacy_nats(
                proc=proc_ready,
                port=unused_port,
                token="tok",
                log_path=log_ready,
                timeout_seconds=0.15,
                poll_interval_seconds=0.02,
            )
    assert not any(r.levelno >= logging.ERROR for r in caplog.records)
    assert "ConnectionRefusedError" not in caplog.text

    # 5. Delayed readiness lines written asynchronously -> waits cleanly and connects via mocked nats.connect.
    log_delayed = tmp_path / "delayed.log"
    log_delayed.write_text("[4646] Starting nats-server\n", encoding="utf-8")
    proc_delayed = SimpleNamespace(pid=4646, returncode=None, poll=lambda: None)
    connect_calls: list[dict[str, Any]] = []
    fake_nc = SimpleNamespace(connected=True)

    async def _write_ready_soon() -> None:
        await asyncio.sleep(0.04)
        with log_delayed.open("a", encoding="utf-8") as fh:
            fh.write("[4646] Listening for client connections on 127.0.0.1:50060\n[4646] Server is ready\n")

    import nats as _nats_mod

    orig_connect = _nats_mod.connect

    async def _fake_connect(**kwargs: Any) -> Any:
        connect_calls.append(kwargs)
        # Exercise startup error_cb before connect succeeds (must not log WARNING/ERROR)
        err_cb = kwargs["error_cb"]
        if len(connect_calls) == 1:
            await err_cb(ConnectionRefusedError("transient startup refusal"))
            raise ConnectionRefusedError("transient startup refusal")
        return fake_nc

    _nats_mod.connect = _fake_connect  # type: ignore[assignment]
    caplog.clear()
    writer_task = asyncio.create_task(_write_ready_soon())
    try:
        with caplog.at_level(logging.WARNING):
            nc = await gw_mod._connect_temporary_legacy_nats(
                proc=proc_delayed,
                port=50060,
                token="tok-delayed",
                log_path=log_delayed,
                timeout_seconds=2.0,
                poll_interval_seconds=0.01,
            )
            assert nc is fake_nc
            # Post-connect error_cb must still log at WARNING (never silently dropped).
            await connect_calls[-1]["error_cb"](RuntimeError("post-connect disconnect"))
    finally:
        _nats_mod.connect = orig_connect  # type: ignore[assignment]
        await writer_task

    assert len(connect_calls) == 2
    assert not any(r.levelno >= logging.ERROR for r in caplog.records)
    assert any(
        r.levelno == logging.WARNING and "event=gateway_work_upgrade_legacy_nats_error" in r.getMessage()
        for r in caplog.records
    )


@pytest.mark.asyncio
async def test_live_a4_bundled_legacy_global_account_drain_emits_no_connection_refused_error(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A4 live against real nats-server 2.15.3: _drain_bundled_legacy_global_account mounts and drains
    a real pre-0.10 $G JetStream store with zero nats-py ERROR / ConnectionRefusedError tracebacks."""

    import logging
    import shutil
    import subprocess
    from docker.nats_service import stop_local_nats
    from instance_upgrades import gateway_work as gw_mod

    nats_bin = shutil.which("nats-server")
    if nats_bin is None:
        pytest.skip("nats-server binary not on PATH")

    # Seed a genuine pre-0.10 $G JetStream store containing 1 legacy work message.
    seed_store = tmp_path / "bundled-nats-data"
    seed_store.mkdir()
    seed_port = gw_mod._pick_free_loopback_port()
    seed_log = tmp_path / "seed.log"
    seed_conf = tmp_path / "seed.conf"
    seed_conf.write_text(
        json.dumps({"host": "127.0.0.1", "port": seed_port, "jetstream": {"store_dir": str(seed_store)}}) + "\n",
        encoding="utf-8",
    )
    with seed_log.open("wb") as fh:
        seed_proc = subprocess.Popen(
            [nats_bin, "-c", str(seed_conf)],
            stdout=fh,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    try:
        seed_nc = await gw_mod._connect_temporary_legacy_nats(
            proc=seed_proc,
            port=seed_port,
            token="",
            log_path=seed_log,
            timeout_seconds=10.0,
        )
        try:
            js = seed_nc.jetstream()
            work_stream = f"{TEAM.upper()}_WORK"
            await js.add_stream(name=work_stream, subjects=[f"{TEAM}.>"])
            await js.publish(
                f"{TEAM}.agent.lead_1.work",
                json.dumps({"msg_content": {"message_class": "Task", "task_id": "t_live_g"}}).encode("utf-8"),
            )
            await seed_nc.flush()
        finally:
            await seed_nc.close()
    finally:
        stop_local_nats(seed_proc, logger=logging.getLogger("test.seed"))

    legacy_g_dir = seed_store / "jetstream" / "$G"
    assert legacy_g_dir.is_dir()

    # Now drain the staged $G store through _drain_bundled_legacy_global_account and capture ERROR logs.
    fake_dlq_js = _FakeStreamJS()
    setter = DeadLetterSetter(_fake_live_host(fake_dlq_js))

    async def _get_setter() -> Any:
        return setter

    caplog.clear()
    with caplog.at_level(logging.ERROR):
        set_aside, _del_c, del_s, issues = await gw_mod._drain_bundled_legacy_global_account(
            legacy_g_dir=legacy_g_dir,
            dlq_js=fake_dlq_js,
            setter_factory=_get_setter,
            team_id=TEAM,
            subject_prefix=TEAM,
            now=NOW,
        )

    assert set_aside == 1
    assert del_s == 1
    assert len(issues) == 1
    assert not legacy_g_dir.exists()
    assert not any(r.levelno >= logging.ERROR for r in caplog.records)
    assert "ConnectionRefusedError" not in caplog.text
