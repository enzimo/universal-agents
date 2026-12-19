"""One-time first-start upgrade for protocol 1 gateway work, delivery references, and blob attachments.

Plan 13C.9 / step 6a (A8):

- **Expected hosts edge backfill (C06):** if an existing ``trust/expected-hosts.json`` from before
  step 6a has a ``gateway``-role host with empty ``edges`` for a team it serves, populate
  ``edges[team] = (host.runtime,)`` once so the installation authority's strict edge validation
  accepts it.
- **Stored agent-side records (SQLite and PostgreSQL):**
  - Converts ``GatewayContext`` chat fields (``session_key``, ``channel_name``, ``user_id``,
    ``chat_id``, ``thread_id``) across snapshots (``active_task_runtime``,
    ``active_task_runtime_records``, ``retired_task_runtime``), deferred inbox
    (``agent_deferred_messages``), turn action outboxes, worker handbacks
    (``worker_task_handbacks``), schedules (``scheduled_messages``, ``scheduled_run_problems``,
    ``schedule_worker_bindings``), archives (``completed_tasks``), conversation history
    (``conversation_task_links``), held departure rows (``person_held_rows``), and pinned memory
    (``pinned_memory_facts_active``, ``pinned_memory_fact_events``) into opaque ``delivery_ref``
    values via ``DeliveryRefs`` and strips all chat fields.
  - Backfills ``gateway_scheduled_targets`` in the gateway store for any schedule whose
    ``session_key`` was converted so scheduled deliveries still resolve to the right chat.
  - Converts legacy ``storage_type="local"`` / ``"nats_object"`` attachment references in stored
    records (including ``conversation_task_links.attachments_json``,
    ``gateway_held_guidance.steering_json``, ``gateway_deliveries.payload_json``, and
    ``gateway_questions.query_payload_json``) into canonical ``UA1_BLOBS``
    ``AttachmentStorageRef`` (``storage_type="blob"``) references when a valid digest and size
    are present.
  - Any record with chat fields that lacks both ``session_key`` and ``delivery_ref``, any legacy
    attachment lacking a valid digest, or any unconvertible deferred entry for a deleted wrapper
    kind is never silently dropped: the obsolete fields/entries are cleared or removed, logged with
    identifiers, and reported to administrators in one durable Access Inbox notice
    (``AccessNoticeKind.GATEWAY_WORK_UPGRADE``).
- **Old queued messages in ``<prefix>_WORK`` and legacy stream removal (NATS JetStream, Stage 7):**
  - Checks whether ``<prefix>_WORK`` or ``<prefix>_DEAD_LETTER`` exist; if neither exists,
    skips joining ``MessageHost`` and makes no NATS changes.
  - Scans ``<prefix>_WORK`` via ``STREAM.MSG.GET`` (``next_by_subj``) and drains every
    remaining message (including ``ScheduledMessage``, delegated ``Task``, unknown classes,
    and unreadable/malformed bytes).
  - Checks ``UA1_DLQ_<team>`` room before moving anything; stops with a plain error without
    modifying ``<prefix>_WORK``, deleting legacy streams, or writing the upgrade marker if
    room is insufficient.
  - Sets each remaining message aside into ``UA1_DLQ_<team>`` with reason ``upgrade_old_format``
    via ``DeadLetterSetter``, persists the administrator notice entry to the pending report, and
    deletes that exact sequence from ``<prefix>_WORK`` only after both succeed.
  - Deletes any obsolete ``lead_<team>`` consumer and then deletes both ``<prefix>_WORK`` and
    ``<prefix>_DEAD_LETTER`` (including when only ``<prefix>_DEAD_LETTER`` exists).
  - Prunes remaining obsolete deferred-inbox rows in ``agent_deferred_messages`` (including
    Stage-7 ``ControlInstruction``, ``ScheduledMessage``, ``RetiredGatewayCommand``, and the
    four retired 0.9 command class names on both 0.9→7 and Stage-6→7 upgrades) inside a
    transaction (``BEGIN IMMEDIATE`` on SQLite, ``ORDER BY owner_agent_id FOR UPDATE`` on
    PostgreSQL) while preserving active protocol 1 deferred ``Task`` / ``TaskQuery`` / result rows.
- **Idempotency:** once ``state/upgrades/gateway-work.json`` records completion for the current
  team and no pending report remains, a second start returns ``already_done=True`` without touching
  any store, trust file, or NATS stream.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import logging
import os
import re
import sqlite3
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final, Literal

from nats.js.errors import APIError, NotFoundError

from ua_kernel.person_roles import PERSON_ROLE_ADMIN
from custom_messages.contracts.access_v2 import AccessNoticeKind, AccessNoticeV1
from custom_messages.wire.kinds import MAX_FRAME_BYTES
from custom_transport.protocol1.dead_letters import (
    JS_ERR_NO_MESSAGE_FOUND,
    JS_ERR_STREAM_NOT_FOUND,
    DeadLetterSetter,
    _safe_parse_json_object,
    extract_old_envelope_summary,
)
from custom_transport.protocol1.delivery_refs import DeliveryRefs, ensure_delivery_ref_key
from custom_transport.protocol1.work_blobs import (
    canonical_sha256_b64url,
    sha256_hex_from_b64url,
    validate_protocol1_media_type,
)
from installation_authority.expected_hosts import (
    GATEWAY_ROLE,
    read_expected_hosts,
    write_expected_hosts,
)
from ua_kernel.instance_layout import InstanceLayout
from storage.access_repository import AccessRepository
from storage.config import StorageSettings
from storage.postgres_connection import connect_postgres
from storage.runtime_snapshot_layout import canonical_json, payload_digest
from storage.schema_setup import begin_schema_setup
from storage.sql_dialect import POSTGRES, SQLITE, SqlDialect
from storage.sqlite_connection import connect_sqlite
from storage.table_columns import ensure_column, table_column_names

if TYPE_CHECKING:
    from runtime_settings.instance_config import GatewayInstanceConfig

LOGGER = logging.getLogger(__name__)

# Chat fields removed from GatewayContext and every agent-side store in step 6a.
LEGACY_CHAT_FIELDS: Final[tuple[str, ...]] = (
    "session_key",
    "channel_name",
    "user_id",
    "chat_id",
    "thread_id",
)

# Pinned memory columns that held raw chat routing fields before step 6a.
PINNED_MEMORY_CHAT_COLUMNS: Final[tuple[str, ...]] = (
    "source_gateway_session_key",
    "source_channel_name",
    "source_chat_id",
    "source_thread_id",
)
_PINNED_MEMORY_EVENT_CHAT_KEYS: Final[tuple[str, ...]] = (
    *PINNED_MEMORY_CHAT_COLUMNS,
    "gateway_session_key",
    "channel_name",
    "chat_id",
    "thread_id",
)

# Nested JSON string columns that can appear inside person_held_rows.row_json.
_HELD_ROW_JSON_COLUMNS: Final[tuple[str, ...]] = (
    "gateway_context_json",
    "attachments_json",
    "payload_json",
    "query_payload_json",
    "steering_json",
    "schedule_json",
    "task_data",
    "before_json",
    "after_json",
)

# Conservative per-message overhead for dlq.notice + headers when checking UA1_DLQ_<team> room.
_DLQ_NOTICE_OVERHEAD_BYTES: Final[int] = 4096

# Upgrade stage persisted in state/upgrades/gateway-work.json.
# Stage 1 = step 6a (DB chat/attachment migration + person task/query/notification work drain).
# Stage 2 = step 6b (credential form, manual signup, and tool setup work drain + retired SignupAutomationResult cleanup).
# Stage 3 = step 7a (agent-to-agent credential/signup legacy work drain into UA1_DLQ_<team>).
# Stage 4 = step 7b (WorkerTaskHandbackV1 wrapper drain/conversion + runtime_task_custody migration and drop).
# Stage 5 = step 8 (moved operational/control wrapper drain: ManagerRuntimeWorkCommand, PersonStandingCommandV1, TaskProgressStatus, TaskStatus, TaskSteering).
# Stage 6 = step 9 (moved access resolution notice drain: AccessRequestResolvedV1).
# Stage 7 = step 10 (delete old message wrapper: drain every remaining message in <prefix>_WORK into UA1_DLQ_<team>, delete <prefix>_WORK and <prefix>_DEAD_LETTER, and prune remaining legacy deferred wrapper rows).
CURRENT_UPGRADE_STAGE: Final[int] = 7

_STAGE5_OBSOLETE_DEFERRED_CLASSES: Final[frozenset[str]] = frozenset(
    {
        "ManagerRuntimeWorkCommand",
        "PersonStandingCommandV1",
        "TaskProgressStatus",
        "TaskStatus",
        "TaskSteering",
    }
)
_STAGE6_OBSOLETE_DEFERRED_CLASSES: Final[frozenset[str]] = frozenset(
    {
        "AccessRequestResolvedV1",
    }
)
_STAGE7_OBSOLETE_DEFERRED_CLASSES: Final[frozenset[str]] = frozenset(
    {
        "ControlInstruction",
        "ScheduledMessage",
        "RetiredGatewayCommand",
        "ManagerMemoryCommand",
        "ManagerKnowledgeCommand",
        "ManagerTopicCommand",
        "ManagerScheduleCommand",
    }
)
_OBSOLETE_DEFERRED_CLASSES: Final[frozenset[str]] = frozenset(
    {
        "UserNotification",
        "DeliveryReceipt",
        "AutomationMessage",
        "SignupAutomationResult",
        "WorkerTaskHandbackV1",
        *_STAGE5_OBSOLETE_DEFERRED_CLASSES,
        *_STAGE6_OBSOLETE_DEFERRED_CLASSES,
        *_STAGE7_OBSOLETE_DEFERRED_CLASSES,
    }
)


class DeadLetterRoomInsufficientError(RuntimeError):
    """``UA1_DLQ_<team>`` lacks room for the old queued messages in ``<prefix>_WORK``."""


GATEWAY_WORK_UPGRADE_ISSUE_CATEGORIES: frozenset[str] = frozenset(
    {
        "unconvertible_chat_fields",
        "legacy_attachment",
        "deferred_message_removed",
        "queued_message_set_aside",
        "invalid_settled_handback",
    }
)


@dataclass(frozen=True)
class GatewayWorkUpgradeIssue:
    """One upgrade item requiring an administrator Access Inbox notice (never silently dropped)."""

    category: Literal[
        "unconvertible_chat_fields",
        "legacy_attachment",
        "deferred_message_removed",
        "queued_message_set_aside",
        "invalid_settled_handback",
    ]
    table: str
    record_id: str
    reason: str
    detail: str = ""


@dataclass
class GatewayWorkUpgradeCounts:
    """Counts of records, attachments, edges, queued messages, and legacy streams handled by the gateway-work upgrade."""

    expected_hosts_backfilled: int = 0
    chat_contexts_converted: int = 0
    chat_contexts_unconvertible: int = 0
    pinned_memory_rows_cleared: int = 0
    scheduled_targets_backfilled: int = 0
    attachments_converted: int = 0
    attachments_unconvertible: int = 0
    deferred_messages_removed: int = 0
    worker_handbacks_converted: int = 0
    queued_messages_set_aside: int = 0
    obsolete_consumers_deleted: int = 0
    legacy_streams_deleted: int = 0

    def as_dict(self) -> dict[str, int]:
        return {
            "expected_hosts_backfilled": self.expected_hosts_backfilled,
            "chat_contexts_converted": self.chat_contexts_converted,
            "chat_contexts_unconvertible": self.chat_contexts_unconvertible,
            "pinned_memory_rows_cleared": self.pinned_memory_rows_cleared,
            "scheduled_targets_backfilled": self.scheduled_targets_backfilled,
            "attachments_converted": self.attachments_converted,
            "attachments_unconvertible": self.attachments_unconvertible,
            "deferred_messages_removed": self.deferred_messages_removed,
            "worker_handbacks_converted": self.worker_handbacks_converted,
            "queued_messages_set_aside": self.queued_messages_set_aside,
            "obsolete_consumers_deleted": self.obsolete_consumers_deleted,
            "legacy_streams_deleted": self.legacy_streams_deleted,
        }


@dataclass(frozen=True)
class GatewayWorkUpgradeResult:
    """Outcome of running ``upgrade_gateway_work``."""

    already_done: bool = False
    had_legacy_data: bool = False
    counts: GatewayWorkUpgradeCounts = field(default_factory=GatewayWorkUpgradeCounts)
    issues: tuple[GatewayWorkUpgradeIssue, ...] = ()
    notice_stored: bool = False


@dataclass(frozen=True)
class _ScheduledTargetBackfill:
    scheduled_job_id: str
    session_key: str
    conversation_id: str | None
    owner_canonical_user_id: str | None


@dataclass
class _UpgradeContext:
    team_id: str
    now: datetime
    delivery_refs: DeliveryRefs
    counts: GatewayWorkUpgradeCounts = field(default_factory=GatewayWorkUpgradeCounts)
    issues: list[GatewayWorkUpgradeIssue] = field(default_factory=list)
    scheduled_targets: list[_ScheduledTargetBackfill] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Storage & DB helpers (SQLite + PostgreSQL)
# ---------------------------------------------------------------------------


def _utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def _dialect_for(storage: StorageSettings) -> SqlDialect:
    return POSTGRES if storage.postgres_dsn else SQLITE


def _same_storage(a: StorageSettings | None, b: StorageSettings | None) -> bool:
    if a is None or b is None:
        return False
    if a.postgres_dsn or b.postgres_dsn:
        return bool(a.postgres_dsn and a.postgres_dsn == b.postgres_dsn)
    return bool(a.sqlite_path and b.sqlite_path and Path(a.sqlite_path).resolve() == Path(b.sqlite_path).resolve())


def _resolve_storages(
    config: "GatewayInstanceConfig", env: Mapping[str, str] | None = None
) -> tuple[StorageSettings | None, StorageSettings | None]:
    source_env = os.environ if env is None else env
    resolve_mgr = getattr(config, "resolve_manager_storage_settings", None)
    manager = resolve_mgr(env=source_env) if callable(resolve_mgr) else getattr(config, "manager_storage_settings", None)
    resolve_state = getattr(config, "resolve_state_storage_settings", None)
    state = resolve_state(env=source_env) if callable(resolve_state) else getattr(config, "state_storage_settings", None)
    return manager, state


def _distinct_storages(
    config: "GatewayInstanceConfig", env: Mapping[str, str] | None = None
) -> list[tuple[str, StorageSettings]]:
    storages: list[tuple[str, StorageSettings]] = []
    manager, gateway = _resolve_storages(config, env=env)
    if manager is not None:
        storages.append(("manager", manager))
    if gateway is not None and not _same_storage(manager, gateway):
        storages.append(("gateway", gateway))
    return storages


def _open_connection(
    storage: StorageSettings, *, create_if_missing: bool = False
) -> Callable[[], Any] | None:
    if storage.postgres_dsn:
        dsn = storage.postgres_dsn
        return lambda: connect_postgres(dsn)
    if not storage.sqlite_path:
        return None
    path = Path(storage.sqlite_path).expanduser()
    if not create_if_missing and not path.is_file():
        return None
    resolved = str(path.resolve())
    if create_if_missing:
        def _connect_creating() -> Any:
            path.parent.mkdir(parents=True, exist_ok=True)
            return connect_sqlite(resolved, row_factory=sqlite3.Row)

        return _connect_creating
    return lambda: connect_sqlite(resolved, row_factory=sqlite3.Row)


def _open_connection_if_exists(storage: StorageSettings) -> Callable[[], Any] | None:
    return _open_connection(storage, create_if_missing=False)


def _table_exists(conn: Any, dialect: SqlDialect, table: str) -> bool:
    if dialect == POSTGRES:
        row = conn.execute("SELECT to_regclass(%s)", (table,)).fetchone()
        return row is not None and row[0] is not None
    row = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?",
        (table,),
    ).fetchone()
    return row is not None


def _table_columns(conn: Any, dialect: SqlDialect, table: str) -> set[str]:
    del dialect
    return table_column_names(conn, table)


def _row_values(row: Any) -> tuple[Any, ...]:
    if isinstance(row, tuple):
        return row
    values = getattr(row, "_values", None)
    if isinstance(values, tuple):
        return values
    if isinstance(row, Mapping):
        return tuple(row.values())
    return tuple(row)


# ---------------------------------------------------------------------------
# Expected-hosts edge backfill (C06)
# ---------------------------------------------------------------------------


def backfill_expected_host_edges(layout: InstanceLayout, *, team_id: str | None = None) -> list[str]:
    """Populate missing ``edges`` on pre-6a ``gateway`` entries in ``trust/expected-hosts.json``."""

    path = layout.trust_expected_hosts_path
    if not path.is_file():
        return []
    hosts = read_expected_hosts(path)
    if not hosts:
        return []
    updated: dict[str, Any] = dict(hosts)
    backfilled: list[str] = []
    for runtime, host in hosts.items():
        if GATEWAY_ROLE not in host.roles:
            continue
        teams = sorted(host.teams)
        if not teams and team_id:
            teams = [team_id]
        edges = dict(host.edges)
        changed = False
        for served_team in teams:
            if not edges.get(served_team):
                edges[served_team] = (host.runtime,)
                changed = True
        if changed:
            updated[runtime] = replace(host, edges=edges)
            backfilled.append(runtime)
    if backfilled:
        write_expected_hosts(path, updated)
        LOGGER.info(
            "Backfilled missing gateway edges in expected-hosts.json for pre-6a host(s). "
            "event=gateway_work_upgrade_edges_backfilled hosts=%s",
            ",".join(sorted(backfilled)),
        )
    return backfilled


# ---------------------------------------------------------------------------
# Chat-field and legacy attachment JSON transformers
# ---------------------------------------------------------------------------


def _convert_gateway_context_dict(
    gc: dict[str, Any],
    *,
    ctx: _UpgradeContext,
    table: str,
    record_id: str,
    scheduled_job_id: str | None = None,
    conversation_id: str | None = None,
    owner_canonical_user_id: str | None = None,
) -> tuple[dict[str, Any], bool]:
    """Convert one ``GatewayContext`` dict in place (on a shallow copy) to ``delivery_ref``."""

    present = [field_name for field_name in LEGACY_CHAT_FIELDS if field_name in gc]
    if not present:
        return gc, False
    updated = dict(gc)
    raw_session_key = updated.get("session_key")
    session_key = str(raw_session_key).strip() if isinstance(raw_session_key, str) else ""
    existing_ref = str(updated.get("delivery_ref") or "").strip()
    non_empty_chat = [
        k for k in LEGACY_CHAT_FIELDS
        if k != "session_key" and isinstance(updated.get(k), str) and updated[k].strip()
    ]
    if session_key:
        if not existing_ref:
            updated["delivery_ref"] = ctx.delivery_refs.ref(session_key)
        ctx.counts.chat_contexts_converted += 1
        effective_schedule_id = scheduled_job_id or (
            str(updated.get("scheduled_job_id") or "").strip() or None
        )
        if effective_schedule_id:
            effective_owner = owner_canonical_user_id or (
                str(updated.get("canonical_user_id") or "").strip() or None
            )
            ctx.scheduled_targets.append(
                _ScheduledTargetBackfill(
                    scheduled_job_id=effective_schedule_id,
                    session_key=session_key,
                    conversation_id=conversation_id,
                    owner_canonical_user_id=effective_owner,
                )
            )
    elif not existing_ref and non_empty_chat:
        ctx.counts.chat_contexts_unconvertible += 1
        ctx.issues.append(
            GatewayWorkUpgradeIssue(
                category="unconvertible_chat_fields",
                table=table,
                record_id=record_id,
                reason="chat_fields_without_session_key",
                detail=f"stripped={','.join(sorted(non_empty_chat))}",
            )
        )
        LOGGER.warning(
            "Stripped legacy chat fields with no session_key or delivery_ref during step 6a upgrade. "
            "event=gateway_work_upgrade_unconvertible_chat table=%s record_id=%s fields=%s",
            table,
            record_id,
            ",".join(sorted(non_empty_chat)),
        )
    for field_name in LEGACY_CHAT_FIELDS:
        updated.pop(field_name, None)
    return updated, True


def _convert_attachment_dict(
    att: dict[str, Any],
    *,
    ctx: _UpgradeContext,
    table: str,
    record_id: str,
) -> tuple[dict[str, Any], bool]:
    """Convert legacy ``storage_type != 'blob'`` refs on one ``UserTaskAttachment`` dict."""

    raw_refs = att.get("storage_refs")
    if not isinstance(raw_refs, list):
        return att, False
    has_non_blob = any(
        isinstance(ref, Mapping) and str(ref.get("storage_type") or "") != "blob"
        for ref in raw_refs
    )
    if not has_non_blob:
        return att, False
    updated = dict(att)
    attachment_id = str(updated.get("attachment_id") or "").strip()
    raw_sha = updated.get("sha256")
    raw_size = updated.get("size_bytes")
    blob_ref_dict: dict[str, Any] | None = None
    if (
        isinstance(raw_sha, str)
        and raw_sha.strip()
        and isinstance(raw_size, int)
        and not isinstance(raw_size, bool)
        and raw_size >= 0
    ):
        try:
            b64_digest = canonical_sha256_b64url(raw_sha.strip())
            hex_digest = sha256_hex_from_b64url(b64_digest)
            media_type = validate_protocol1_media_type(updated.get("content_type"))
            name = (str(updated.get("filename") or "").strip() or attachment_id)[:255]
            blob_ref_dict = {
                "storage_type": "blob",
                "sha256": b64_digest,
                "size": int(raw_size),
                "media_type": media_type,
            }
            if name:
                blob_ref_dict["name"] = name
            updated["sha256"] = hex_digest
            updated["content_type"] = media_type
        except ValueError:
            blob_ref_dict = None
    if blob_ref_dict is not None:
        updated["storage_refs"] = [blob_ref_dict]
        ctx.counts.attachments_converted += 1
        return updated, True
    # Missing or invalid digest/size: keep only valid canonical blob refs (usually empty) and report.
    kept_blob_refs = [
        ref
        for ref in raw_refs
        if (
            isinstance(ref, Mapping)
            and str(ref.get("storage_type") or "") == "blob"
            and bool(ref.get("sha256"))
            and ref.get("size") is not None
            and bool(ref.get("media_type"))
        )
    ]
    updated["storage_refs"] = kept_blob_refs
    ctx.counts.attachments_unconvertible += 1
    ctx.issues.append(
        GatewayWorkUpgradeIssue(
            category="legacy_attachment",
            table=table,
            record_id=record_id,
            reason="attachment_missing_digest_for_blob_ref",
            detail=attachment_id or "unknown_attachment",
        )
    )
    LOGGER.warning(
        "Cleared legacy non-blob attachment storage_ref without a valid SHA-256 digest during step 6a upgrade. "
        "event=gateway_work_upgrade_unconvertible_attachment table=%s record_id=%s attachment_id=%s",
        table,
        record_id,
        attachment_id or "-",
    )
    return updated, True


def _is_attachment_dict(node: Mapping[str, Any]) -> bool:
    return "attachment_id" in node and isinstance(node.get("storage_refs"), list)


def _convert_json_tree(
    node: Any,
    *,
    ctx: _UpgradeContext,
    table: str,
    record_id: str,
    convert_chat_fields: bool = True,
    scheduled_job_id: str | None = None,
    conversation_id: str | None = None,
    owner_canonical_user_id: str | None = None,
) -> tuple[Any, bool]:
    """Recursively convert ``gateway_context`` dicts and legacy non-blob attachment refs."""

    if isinstance(node, list):
        changed_any = False
        out_list: list[Any] = []
        for item in node:
            updated_item, changed = _convert_json_tree(
                item,
                ctx=ctx,
                table=table,
                record_id=record_id,
                convert_chat_fields=convert_chat_fields,
                scheduled_job_id=scheduled_job_id,
                conversation_id=conversation_id,
                owner_canonical_user_id=owner_canonical_user_id,
            )
            changed_any = changed_any or changed
            out_list.append(updated_item)
        return (out_list, True) if changed_any else (node, False)

    if not isinstance(node, dict):
        return node, False

    if _is_attachment_dict(node):
        return _convert_attachment_dict(node, ctx=ctx, table=table, record_id=record_id)

    changed_any = False
    out_dict: dict[str, Any] = {}
    conv_hint = (
        str(node.get("conversation_id") or "").strip() or conversation_id
        if "conversation_id" in node
        else conversation_id
    )
    for key, value in node.items():
        if convert_chat_fields and key == "gateway_context" and isinstance(value, dict):
            updated_gc, gc_changed = _convert_gateway_context_dict(
                value,
                ctx=ctx,
                table=table,
                record_id=record_id,
                scheduled_job_id=scheduled_job_id,
                conversation_id=conv_hint,
                owner_canonical_user_id=owner_canonical_user_id,
            )
            changed_any = changed_any or gc_changed
            out_dict[key] = updated_gc
            continue
        updated_val, val_changed = _convert_json_tree(
            value,
            ctx=ctx,
            table=table,
            record_id=record_id,
            convert_chat_fields=convert_chat_fields,
            scheduled_job_id=scheduled_job_id,
            conversation_id=conv_hint,
            owner_canonical_user_id=owner_canonical_user_id,
        )
        changed_any = changed_any or val_changed
        out_dict[key] = updated_val
    return (out_dict, True) if changed_any else (node, False)


def _raw_may_contain_legacy_data(raw: str | None) -> bool:
    if not raw or not isinstance(raw, str):
        return False
    return any(
        token in raw
        for token in (
            "session_key",
            "channel_name",
            "user_id",
            "chat_id",
            "thread_id",
            "storage_type",
            "DeliveryReceipt",
            "UserNotification",
            "AutomationMessage",
            "automation_id",
            "source_gateway_session_key",
            "source_channel_name",
            "source_chat_id",
            "source_thread_id",
        )
    )


# ---------------------------------------------------------------------------
# Per-table converters
# ---------------------------------------------------------------------------


def _convert_active_task_runtime(conn: Any, dialect: SqlDialect, ctx: _UpgradeContext) -> None:
    p = dialect.bind
    if _table_exists(conn, dialect, "active_task_runtime"):
        rows = conn.execute(
            f"SELECT owner_agent_id, runtime_state_json FROM active_task_runtime "
            f"WHERE (team_id = {p} OR team_id IS NULL)",
            (ctx.team_id,),
        ).fetchall()
        for row in rows:
            owner_agent_id, raw_state = _row_values(row)
            if not _raw_may_contain_legacy_data(raw_state):
                continue
            doc = json.loads(raw_state)
            updated, changed = _convert_json_tree(
                doc, ctx=ctx, table="active_task_runtime", record_id=str(owner_agent_id)
            )
            if changed:
                conn.execute(
                    f"UPDATE active_task_runtime SET runtime_state_json = {p} WHERE owner_agent_id = {p}",
                    (canonical_json(updated), owner_agent_id),
                )

    if not _table_exists(conn, dialect, "active_task_runtime_records"):
        return
    if _table_exists(conn, dialect, "active_task_runtime"):
        rows = conn.execute(
            f"SELECT r.owner_agent_id, r.section, r.record_id, r.payload_json "
            f"FROM active_task_runtime_records r "
            f"WHERE NOT EXISTS (SELECT 1 FROM active_task_runtime s "
            f"WHERE s.owner_agent_id = r.owner_agent_id AND s.team_id IS NOT NULL AND s.team_id <> {p})",
            (ctx.team_id,),
        ).fetchall()
    else:
        rows = conn.execute(
            "SELECT owner_agent_id, section, record_id, payload_json FROM active_task_runtime_records"
        ).fetchall()
    for row in rows:
        owner_agent_id, section, record_id, raw_payload = _row_values(row)
        if not _raw_may_contain_legacy_data(raw_payload):
            continue
        doc = json.loads(raw_payload)
        updated, changed = _convert_json_tree(
            doc, ctx=ctx, table=f"active_task_runtime_records:{section}", record_id=str(record_id)
        )
        if changed:
            serialized = canonical_json(updated)
            conn.execute(
                f"UPDATE active_task_runtime_records SET payload_json = {p}, payload_digest = {p} "
                f"WHERE owner_agent_id = {p} AND section = {p} AND record_id = {p}",
                (serialized, payload_digest(serialized), owner_agent_id, section, record_id),
            )


def _convert_retired_records_list(
    parsed_records: Any, *, ctx: _UpgradeContext, archive_id: str
) -> tuple[Any, bool]:
    if not isinstance(parsed_records, list):
        return _convert_json_tree(
            parsed_records, ctx=ctx, table="retired_task_runtime", record_id=archive_id
        )
    changed_any = False
    out_records: list[Any] = []
    for item in parsed_records:
        if isinstance(item, dict) and isinstance(item.get("payload_json"), str):
            raw_inner = item["payload_json"]
            if _raw_may_contain_legacy_data(raw_inner):
                inner_doc = json.loads(raw_inner)
                updated_inner, inner_changed = _convert_json_tree(
                    inner_doc,
                    ctx=ctx,
                    table=f"retired_task_runtime:{item.get('section', 'record')}",
                    record_id=f"{archive_id}:{item.get('record_id', '')}",
                )
                if inner_changed:
                    new_item = dict(item)
                    serialized = canonical_json(updated_inner)
                    new_item["payload_json"] = serialized
                    if "payload_digest" in new_item:
                        new_item["payload_digest"] = payload_digest(serialized)
                    out_records.append(new_item)
                    changed_any = True
                    continue
        updated_item, item_changed = _convert_json_tree(
            item, ctx=ctx, table="retired_task_runtime", record_id=archive_id
        )
        changed_any = changed_any or item_changed
        out_records.append(updated_item)
    return (out_records, True) if changed_any else (parsed_records, False)


def _convert_retired_task_runtime(conn: Any, dialect: SqlDialect, ctx: _UpgradeContext) -> None:
    if not _table_exists(conn, dialect, "retired_task_runtime"):
        return
    p = dialect.bind
    rows = conn.execute(
        f"SELECT archive_id, runtime_state_json, records_json FROM retired_task_runtime "
        f"WHERE (team_id = {p} OR team_id IS NULL)",
        (ctx.team_id,),
    ).fetchall()
    for row in rows:
        archive_id, raw_state, raw_records = _row_values(row)
        state_changed = False
        records_changed = False
        new_state = raw_state
        new_records = raw_records
        if _raw_may_contain_legacy_data(raw_state):
            updated, state_changed = _convert_json_tree(
                json.loads(raw_state), ctx=ctx, table="retired_task_runtime", record_id=str(archive_id)
            )
            if state_changed:
                new_state = canonical_json(updated)
        if _raw_may_contain_legacy_data(raw_records):
            updated_records, records_changed = _convert_retired_records_list(
                json.loads(raw_records), ctx=ctx, archive_id=str(archive_id)
            )
            if records_changed:
                new_records = canonical_json(updated_records)
        if state_changed or records_changed:
            conn.execute(
                f"UPDATE retired_task_runtime SET runtime_state_json = {p}, records_json = {p} WHERE archive_id = {p}",
                (new_state, new_records, archive_id),
            )


def _deferred_item_obsolete_class(item: Any) -> str | None:
    """Return the content class name if a deferred envelope is an obsolete deleted wrapper class.

    Per C03, active deferred ``SecureCredentialCollectionResult`` and ``ToolSetupResultV1``
    (admitted by ``AgentProtocol1WorkBridge``) and agent-to-agent delegate credential/signup
    requests stay intact in ``agent_deferred_messages``; only retired wrapper classes with no
    agent handler (``UserNotification``, ``DeliveryReceipt``, ``AutomationMessage``,
    ``SignupAutomationResult``) are removed.
    """

    if not isinstance(item, Mapping):
        return None
    content = item.get("msg_content")
    if not isinstance(content, Mapping):
        return None
    msg_cls = content.get("message_class")
    if isinstance(msg_cls, str) and msg_cls in _OBSOLETE_DEFERRED_CLASSES:
        return msg_cls
    if "notification_id" in content and "urgency" in content and "text" in content:
        return "UserNotification"
    if "delivered_at" in content and "delivery_via" in content and "task_id" in content and "conversation_id" in content:
        return "DeliveryReceipt"
    if "automation_id" in content or "automation_type" in content:
        return "AutomationMessage"
    if "signup_request_id" in content and ("status" in content or "result_type" in content):
        return "SignupAutomationResult"
    if "schedule_id" in content:
        return "ScheduledMessage"
    return None


def _convert_agent_deferred_messages(conn: Any, dialect: SqlDialect, ctx: _UpgradeContext) -> None:
    if not _table_exists(conn, dialect, "agent_deferred_messages"):
        return
    p = dialect.bind
    rows = conn.execute(
        f"SELECT owner_agent_id, messages_json FROM agent_deferred_messages "
        f"WHERE (team_id = {p} OR team_id IS NULL)",
        (ctx.team_id,),
    ).fetchall()
    for row in rows:
        owner_agent_id, raw_messages = _row_values(row)
        if not raw_messages or not _raw_may_contain_legacy_data(raw_messages):
            # Still inspect for obsolete deferred wrapper entries even without chat fields (C06).
            if not raw_messages or (
                '"notification_id"' not in raw_messages
                and '"delivery_via"' not in raw_messages
                and '"automation_id"' not in raw_messages
                and '"signup_request_id"' not in raw_messages
                and '"schedule_id"' not in raw_messages
                and not any(f'"{cls}"' in raw_messages for cls in _OBSOLETE_DEFERRED_CLASSES)
            ):
                continue
        parsed = json.loads(raw_messages)
        if not isinstance(parsed, list):
            continue
        changed = False
        kept: list[Any] = []
        for idx, item in enumerate(parsed):
            obsolete_cls = _deferred_item_obsolete_class(item)
            if obsolete_cls is not None:
                msg_id = str((item.get("msg_header") or {}).get("message_id") or f"idx:{idx}")
                ctx.counts.deferred_messages_removed += 1
                ctx.issues.append(
                    GatewayWorkUpgradeIssue(
                        category="deferred_message_removed",
                        table="agent_deferred_messages",
                        record_id=f"{owner_agent_id}:{msg_id}",
                        reason=f"obsolete_wrapper_{obsolete_cls}",
                        detail="Removed obsolete deferred wrapper entry.",
                    )
                )
                LOGGER.warning(
                    "Removed obsolete deferred message during gateway-work upgrade. "
                    "event=gateway_work_upgrade_deferred_removed owner_agent_id=%s message_id=%s class=%s",
                    owner_agent_id,
                    msg_id,
                    obsolete_cls,
                )
                changed = True
                continue
            updated_item, item_changed = _convert_json_tree(
                item,
                ctx=ctx,
                table="agent_deferred_messages",
                record_id=f"{owner_agent_id}:{idx}",
            )
            changed = changed or item_changed
            kept.append(updated_item)
        if changed:
            conn.execute(
                f"UPDATE agent_deferred_messages SET messages_json = {p} WHERE owner_agent_id = {p}",
                (canonical_json(kept), owner_agent_id),
            )


def _remove_stage2_obsolete_deferred_messages(
    manager_storage: StorageSettings | None,
    *,
    team_id: str,
    counts: GatewayWorkUpgradeCounts,
    persist_issues: Callable[[Sequence[GatewayWorkUpgradeIssue]], None],
) -> list[GatewayWorkUpgradeIssue]:
    """For stage-1 -> stage-2 upgrades, prune only retired ``SignupAutomationResult`` rows (C03)."""

    if manager_storage is None:
        return []
    connect = _open_connection_if_exists(manager_storage)
    if connect is None:
        return []
    dialect = _dialect_for(manager_storage)
    p = dialect.bind
    issues: list[GatewayWorkUpgradeIssue] = []
    with connect() as conn:
        if not _table_exists(conn, dialect, "agent_deferred_messages"):
            return []
        if dialect == SQLITE:
            conn.execute("BEGIN IMMEDIATE")
        lock_clause = " ORDER BY owner_agent_id FOR UPDATE" if dialect == POSTGRES else ""
        try:
            rows = conn.execute(
                f"SELECT owner_agent_id, messages_json FROM agent_deferred_messages "
                f"WHERE (team_id = {p} OR team_id IS NULL){lock_clause}",
                (team_id,),
            ).fetchall()
            for row in rows:
                owner_agent_id, raw_messages = _row_values(row)
                if not raw_messages or (
                    '"signup_request_id"' not in raw_messages
                    and '"SignupAutomationResult"' not in raw_messages
                ):
                    continue
                parsed = json.loads(raw_messages)
                if not isinstance(parsed, list):
                    continue
                kept: list[Any] = []
                row_changed = False
                for idx, item in enumerate(parsed):
                    if _deferred_item_obsolete_class(item) == "SignupAutomationResult":
                        msg_id = str((item.get("msg_header") or {}).get("message_id") or f"idx:{idx}")
                        counts.deferred_messages_removed += 1
                        issues.append(
                            GatewayWorkUpgradeIssue(
                                category="deferred_message_removed",
                                table="agent_deferred_messages",
                                record_id=f"{owner_agent_id}:{msg_id}",
                                reason="obsolete_wrapper_SignupAutomationResult",
                                detail="Removed retired SignupAutomationResult deferred wrapper entry.",
                            )
                        )
                        LOGGER.warning(
                            "Removed retired SignupAutomationResult deferred message during stage-2 upgrade. "
                            "event=gateway_work_upgrade_deferred_removed owner_agent_id=%s message_id=%s class=%s",
                            owner_agent_id,
                            msg_id,
                            "SignupAutomationResult",
                        )
                        row_changed = True
                        continue
                    kept.append(item)
                if row_changed:
                    conn.execute(
                        f"UPDATE agent_deferred_messages SET messages_json = {p} WHERE owner_agent_id = {p}",
                        (canonical_json(kept), owner_agent_id),
                    )
            if issues:
                persist_issues(issues)
            conn.commit()
        except BaseException:
            conn.rollback()
            raise
    return issues


def _extract_delivery_ref(doc: Any) -> str:
    if not isinstance(doc, Mapping):
        return ""
    candidates: list[Any] = [doc.get("gateway_context")]
    for meta_key in ("payload_meta", "msg_meta", "meta"):
        nested = doc.get(meta_key)
        if isinstance(nested, Mapping):
            candidates.append(nested.get("gateway_context"))
    for gc in candidates:
        if isinstance(gc, Mapping) and gc.get("delivery_ref"):
            return str(gc["delivery_ref"]).strip()
    return ""


def _extract_conversation_id(doc: Any) -> str | None:
    if not isinstance(doc, Mapping):
        return None
    direct = str(doc.get("conversation_id") or "").strip()
    if direct:
        return direct
    for key in ("payload_meta", "msg_meta", "meta", "payload"):
        nested_map = doc.get(key)
        if isinstance(nested_map, Mapping):
            nested = str(nested_map.get("conversation_id") or "").strip()
            if nested:
                return nested
    return None


def _parse_json_or_none(raw: Any) -> Any:
    if not isinstance(raw, str) or not raw.strip():
        return None
    with contextlib.suppress(ValueError):
        return json.loads(raw)
    return None


def _convert_scheduled_message_row(
    conn: Any,
    dialect: SqlDialect,
    ctx: _UpgradeContext,
    *,
    schedule_id: str,
    raw_payload: Any,
    owner_uid: str | None,
    raw_schedule_json: Any,
    existing_col_ref: str,
    has_schedule_json: bool,
    has_delivery_ref_col: bool,
) -> None:
    p = dialect.bind
    parsed_payload = _parse_json_or_none(raw_payload)
    parsed_sched = _parse_json_or_none(raw_schedule_json) if has_schedule_json else None
    conv_hint = _extract_conversation_id(parsed_payload) or _extract_conversation_id(parsed_sched)

    payload_changed = False
    new_payload = raw_payload
    payload_doc: Any = parsed_payload
    if isinstance(raw_payload, str) and parsed_payload is not None and _raw_may_contain_legacy_data(raw_payload):
        updated_doc, payload_changed = _convert_json_tree(
            parsed_payload,
            ctx=ctx,
            table="scheduled_messages",
            record_id=schedule_id,
            scheduled_job_id=schedule_id,
            conversation_id=conv_hint,
            owner_canonical_user_id=owner_uid,
        )
        if payload_changed:
            new_payload = canonical_json(updated_doc)
            payload_doc = updated_doc

    sched_changed = False
    new_sched_json = raw_schedule_json
    sched_doc: Any = parsed_sched
    if (
        has_schedule_json
        and isinstance(raw_schedule_json, str)
        and parsed_sched is not None
        and _raw_may_contain_legacy_data(raw_schedule_json)
    ):
        updated_sdoc, sched_changed = _convert_json_tree(
            parsed_sched,
            ctx=ctx,
            table="scheduled_messages:schedule_json",
            record_id=schedule_id,
            scheduled_job_id=schedule_id,
            conversation_id=conv_hint,
            owner_canonical_user_id=owner_uid,
        )
        if sched_changed:
            new_sched_json = canonical_json(updated_sdoc)
            sched_doc = updated_sdoc

    derived_ref = (
        _extract_delivery_ref(sched_doc)
        or _extract_delivery_ref(payload_doc)
        or existing_col_ref
    )
    col_ref_changed = has_delivery_ref_col and bool(derived_ref) and derived_ref != existing_col_ref
    if not (payload_changed or sched_changed or col_ref_changed):
        return
    sets: list[str] = []
    params: list[Any] = []
    if payload_changed:
        sets.append(f"payload_json = {p}")
        params.append(new_payload)
    if has_schedule_json and sched_changed:
        sets.append(f"schedule_json = {p}")
        params.append(new_sched_json)
    if has_delivery_ref_col and col_ref_changed:
        sets.append(f"delivery_ref = {p}")
        params.append(derived_ref)
    params.append(schedule_id)
    conn.execute(f"UPDATE scheduled_messages SET {', '.join(sets)} WHERE schedule_id = {p}", tuple(params))


def _convert_scheduled_messages(conn: Any, dialect: SqlDialect, ctx: _UpgradeContext) -> None:
    if not _table_exists(conn, dialect, "scheduled_messages"):
        return
    begin_schema_setup(conn, "storage.schedule_repository")
    ensure_column(conn, "scheduled_messages", "delivery_ref", "TEXT", logger=LOGGER)
    p = dialect.bind
    columns = _table_columns(conn, dialect, "scheduled_messages")
    has_delivery_ref_col = "delivery_ref" in columns
    has_schedule_json = "schedule_json" in columns
    select_cols = ["schedule_id", "payload_json", "owner_canonical_user_id"]
    if has_schedule_json:
        select_cols.append("schedule_json")
    if has_delivery_ref_col:
        select_cols.append("delivery_ref")
    rows = conn.execute(
        f"SELECT {', '.join(select_cols)} FROM scheduled_messages "
        f"WHERE (claim_team_id = {p} OR claim_team_id IS NULL)",
        (ctx.team_id,),
    ).fetchall()
    for row in rows:
        vals = _row_values(row)
        offset = 3
        raw_schedule_json = vals[offset] if has_schedule_json else None
        if has_schedule_json:
            offset += 1
        existing_col_ref = str(vals[offset] or "").strip() if has_delivery_ref_col else ""
        _convert_scheduled_message_row(
            conn,
            dialect,
            ctx,
            schedule_id=str(vals[0]),
            raw_payload=vals[1],
            owner_uid=str(vals[2] or "").strip() or None,
            raw_schedule_json=raw_schedule_json,
            existing_col_ref=existing_col_ref,
            has_schedule_json=has_schedule_json,
            has_delivery_ref_col=has_delivery_ref_col,
        )


def _convert_simple_json_columns(
    conn: Any,
    dialect: SqlDialect,
    ctx: _UpgradeContext,
    *,
    table: str,
    pk_column: str,
    json_columns: Sequence[str],
    team_column: str | None = None,
    convert_chat_fields: bool = True,
) -> None:
    if not _table_exists(conn, dialect, table):
        return
    existing_cols = _table_columns(conn, dialect, table)
    active_cols = [col for col in json_columns if col in existing_cols]
    if not active_cols:
        return
    p = dialect.bind
    where = ""
    params: tuple[Any, ...] = ()
    if team_column and team_column in existing_cols:
        where = f" WHERE ({team_column} = {p} OR {team_column} IS NULL)"
        params = (ctx.team_id,)
    rows = conn.execute(
        f"SELECT {pk_column}, {', '.join(active_cols)} FROM {table}{where}",
        params,
    ).fetchall()
    for row in rows:
        vals = _row_values(row)
        pk_val = vals[0]
        updates: list[tuple[str, str]] = []
        for idx, col in enumerate(active_cols):
            raw = vals[idx + 1]
            if not _raw_may_contain_legacy_data(raw):
                continue
            doc = json.loads(raw)
            updated_doc, changed = _convert_json_tree(
                doc,
                ctx=ctx,
                table=f"{table}.{col}",
                record_id=str(pk_val),
                convert_chat_fields=convert_chat_fields,
            )
            if changed:
                updates.append((col, canonical_json(updated_doc)))
        if updates:
            set_sql = ", ".join(f"{col} = {p}" for col, _ in updates)
            if team_column and team_column in existing_cols:
                conn.execute(
                    f"UPDATE {table} SET {set_sql} WHERE {pk_column} = {p} "
                    f"AND ({team_column} = {p} OR {team_column} IS NULL)",
                    (*(val for _, val in updates), pk_val, ctx.team_id),
                )
            else:
                conn.execute(
                    f"UPDATE {table} SET {set_sql} WHERE {pk_column} = {p}",
                    (*(val for _, val in updates), pk_val),
                )


def _convert_conversation_task_links(conn: Any, dialect: SqlDialect, ctx: _UpgradeContext) -> None:
    if not _table_exists(conn, dialect, "conversation_task_links"):
        return
    p = dialect.bind
    columns = _table_columns(conn, dialect, "conversation_task_links")
    has_gc = "gateway_context_json" in columns
    has_att = "attachments_json" in columns
    if not has_gc and not has_att:
        return
    select_cols = ["conversation_id", "task_id"]
    if has_gc:
        select_cols.append("gateway_context_json")
    if has_att:
        select_cols.append("attachments_json")
    rows = conn.execute(f"SELECT {', '.join(select_cols)} FROM conversation_task_links").fetchall()
    for row in rows:
        vals = _row_values(row)
        conv_id, task_id = str(vals[0]), str(vals[1])
        record_id = f"{conv_id}:{task_id}"
        offset = 2
        raw_gc = vals[offset] if has_gc else None
        if has_gc:
            offset += 1
        raw_att = vals[offset] if has_att else None
        updates: list[tuple[str, str]] = []
        if has_gc and isinstance(raw_gc, str) and _raw_may_contain_legacy_data(raw_gc):
            gc_doc = json.loads(raw_gc)
            if isinstance(gc_doc, dict):
                updated_gc, gc_changed = _convert_gateway_context_dict(
                    gc_doc,
                    ctx=ctx,
                    table="conversation_task_links",
                    record_id=record_id,
                    conversation_id=conv_id,
                )
                if gc_changed:
                    updates.append(("gateway_context_json", canonical_json(updated_gc)))
        if has_att and isinstance(raw_att, str) and _raw_may_contain_legacy_data(raw_att):
            att_doc = json.loads(raw_att)
            updated_att, att_changed = _convert_json_tree(
                att_doc,
                ctx=ctx,
                table="conversation_task_links.attachments_json",
                record_id=record_id,
                convert_chat_fields=False,
            )
            if att_changed:
                updates.append(("attachments_json", canonical_json(updated_att)))
        if updates:
            set_sql = ", ".join(f"{col} = {p}" for col, _ in updates)
            conn.execute(
                f"UPDATE conversation_task_links SET {set_sql} WHERE conversation_id = {p} AND task_id = {p}",
                (*(val for _, val in updates), conv_id, task_id),
            )


def _strip_pinned_memory_json_chat_fields(doc: Any) -> tuple[Any, bool]:
    if not isinstance(doc, dict):
        return doc, False
    present = [k for k in _PINNED_MEMORY_EVENT_CHAT_KEYS if k in doc and doc[k] is not None]
    if not present:
        return doc, False
    updated = dict(doc)
    for k in present:
        updated[k] = None
    return updated, True


def _convert_person_held_rows(conn: Any, dialect: SqlDialect, ctx: _UpgradeContext) -> None:
    if not _table_exists(conn, dialect, "person_held_rows"):
        return
    p = dialect.bind
    rows = conn.execute(
        f"SELECT held_row_id, source_table, row_json FROM person_held_rows WHERE team_id = {p}",
        (ctx.team_id,),
    ).fetchall()
    for row in rows:
        held_row_id, source_table, raw_row_json = _row_values(row)
        if not _raw_may_contain_legacy_data(raw_row_json) and source_table != "scheduled_messages":
            continue
        parsed = json.loads(raw_row_json)
        if not isinstance(parsed, dict):
            continue
        updated = dict(parsed)
        changed = False
        # Direct pinned_memory chat columns in a held row.
        for col in PINNED_MEMORY_CHAT_COLUMNS:
            if col in updated and updated[col] is not None:
                updated[col] = None
                ctx.counts.pinned_memory_rows_cleared += 1
                changed = True
        is_held_schedule = source_table == "scheduled_messages"
        sched_hint = str(updated.get("schedule_id") or "").strip() or None if is_held_schedule else None
        owner_hint = (
            str(updated.get("owner_canonical_user_id") or "").strip() or None
            if is_held_schedule
            else None
        )
        conv_hint = (
            _extract_conversation_id(_parse_json_or_none(updated.get("payload_json")))
            or _extract_conversation_id(_parse_json_or_none(updated.get("schedule_json")))
            if is_held_schedule
            else None
        )
        # Nested JSON string columns in held rows (conversation_task_links, scheduled_messages, etc.).
        for col in _HELD_ROW_JSON_COLUMNS:
            raw_nested = updated.get(col)
            if not isinstance(raw_nested, str) or not _raw_may_contain_legacy_data(raw_nested):
                continue
            nested_doc = json.loads(raw_nested)
            if col == "gateway_context_json" and isinstance(nested_doc, dict):
                new_nested, nested_changed = _convert_gateway_context_dict(
                    nested_doc,
                    ctx=ctx,
                    table=f"person_held_rows:{source_table}",
                    record_id=str(held_row_id),
                )
            elif col in ("before_json", "after_json"):
                new_nested, nested_changed = _strip_pinned_memory_json_chat_fields(nested_doc)
            else:
                new_nested, nested_changed = _convert_json_tree(
                    nested_doc,
                    ctx=ctx,
                    table=f"person_held_rows:{source_table}.{col}",
                    record_id=str(held_row_id),
                    scheduled_job_id=sched_hint,
                    conversation_id=conv_hint,
                    owner_canonical_user_id=owner_hint,
                )
            if nested_changed:
                updated[col] = canonical_json(new_nested)
                changed = True
        if is_held_schedule:
            derived_ref = _extract_delivery_ref(
                _parse_json_or_none(updated.get("schedule_json"))
            ) or _extract_delivery_ref(_parse_json_or_none(updated.get("payload_json")))
            existing_held_ref = str(updated.get("delivery_ref") or "").strip()
            if derived_ref and derived_ref != existing_held_ref:
                updated["delivery_ref"] = derived_ref
                changed = True
        updated, tree_changed = _convert_json_tree(
            updated,
            ctx=ctx,
            table=f"person_held_rows:{source_table}",
            record_id=str(held_row_id),
        )
        if changed or tree_changed:
            conn.execute(
                f"UPDATE person_held_rows SET row_json = {p} WHERE held_row_id = {p}",
                (canonical_json(updated), held_row_id),
            )


def _clear_pinned_memory_chat_columns(
    conn: Any, dialect: SqlDialect, ctx: _UpgradeContext, *, table: str, cols: set[str]
) -> None:
    chat_cols = [c for c in PINNED_MEMORY_CHAT_COLUMNS if c in cols]
    if not chat_cols:
        return
    p = dialect.bind
    non_null_cond = " OR ".join(f"{c} IS NOT NULL" for c in chat_cols)
    set_null_sql = ", ".join(f"{c} = NULL" for c in chat_cols)
    if "team_id" in cols:
        cursor = conn.execute(
            f"UPDATE {table} SET {set_null_sql} "
            f"WHERE (team_id = {p} OR team_id = '' OR team_id IS NULL) AND ({non_null_cond})",
            (ctx.team_id,),
        )
    else:
        cursor = conn.execute(f"UPDATE {table} SET {set_null_sql} WHERE ({non_null_cond})")
    if getattr(cursor, "rowcount", 0) and cursor.rowcount > 0:
        ctx.counts.pinned_memory_rows_cleared += int(cursor.rowcount)


def _strip_pinned_event_json(raw: Any) -> tuple[Any, bool]:
    if not isinstance(raw, str) or not _raw_may_contain_legacy_data(raw):
        return raw, False
    updated, changed = _strip_pinned_memory_json_chat_fields(json.loads(raw))
    return (canonical_json(updated), True) if changed else (raw, False)


def _convert_pinned_memory_event_payloads(
    conn: Any, dialect: SqlDialect, ctx: _UpgradeContext, *, cols: set[str]
) -> None:
    if "before_json" not in cols or "after_json" not in cols:
        return
    p = dialect.bind
    has_team = "team_id" in cols
    where = f"WHERE (team_id = {p} OR team_id = '' OR team_id IS NULL)" if has_team else ""
    params: tuple[Any, ...] = (ctx.team_id,) if has_team else ()
    rows = conn.execute(
        f"SELECT event_id, before_json, after_json FROM pinned_memory_fact_events {where}",
        params,
    ).fetchall()
    for row in rows:
        event_id, raw_before, raw_after = _row_values(row)
        new_before, before_changed = _strip_pinned_event_json(raw_before)
        new_after, after_changed = _strip_pinned_event_json(raw_after)
        if before_changed or after_changed:
            conn.execute(
                f"UPDATE pinned_memory_fact_events SET before_json = {p}, after_json = {p} "
                f"WHERE event_id = {p}",
                (new_before, new_after, event_id),
            )
            ctx.counts.pinned_memory_rows_cleared += 1


def _convert_pinned_memory(conn: Any, dialect: SqlDialect, ctx: _UpgradeContext) -> None:
    for table in ("pinned_memory_facts_active", "pinned_memory_fact_events"):
        if not _table_exists(conn, dialect, table):
            continue
        cols = _table_columns(conn, dialect, table)
        _clear_pinned_memory_chat_columns(conn, dialect, ctx, table=table, cols=cols)
        if table == "pinned_memory_fact_events":
            _convert_pinned_memory_event_payloads(conn, dialect, ctx, cols=cols)


def _backfill_gateway_scheduled_targets(
    conn: Any, dialect: SqlDialect, ctx: _UpgradeContext
) -> None:
    if not ctx.scheduled_targets:
        return
    _ensure_gateway_scheduled_targets_table(conn, dialect)
    p = dialect.bind
    now_iso = ctx.now.isoformat()
    cols = _table_columns(conn, dialect, "gateway_scheduled_targets")
    has_owner = "owner_canonical_user_id" in cols
    seen: set[str] = set()
    for target in ctx.scheduled_targets:
        if target.scheduled_job_id in seen:
            continue
        seen.add(target.scheduled_job_id)
        if has_owner:
            cursor = conn.execute(
                f"INSERT INTO gateway_scheduled_targets "
                f"(scheduled_job_id, session_key, conversation_id, owner_canonical_user_id, created_at, updated_at) "
                f"VALUES ({p}, {p}, {p}, {p}, {p}, {p}) "
                f"ON CONFLICT(scheduled_job_id) DO NOTHING",
                (
                    target.scheduled_job_id,
                    target.session_key,
                    target.conversation_id,
                    target.owner_canonical_user_id,
                    now_iso,
                    now_iso,
                ),
            )
        else:
            cursor = conn.execute(
                f"INSERT INTO gateway_scheduled_targets "
                f"(scheduled_job_id, session_key, conversation_id, created_at, updated_at) "
                f"VALUES ({p}, {p}, {p}, {p}, {p}) "
                f"ON CONFLICT(scheduled_job_id) DO NOTHING",
                (
                    target.scheduled_job_id,
                    target.session_key,
                    target.conversation_id,
                    now_iso,
                    now_iso,
                ),
            )
        if getattr(cursor, "rowcount", 0) and cursor.rowcount > 0:
            ctx.counts.scheduled_targets_backfilled += int(cursor.rowcount)


# ---------------------------------------------------------------------------
# Old queued messages in <prefix>_WORK (NATS JetStream)
# ---------------------------------------------------------------------------


_VALID_DLQ_SUBJECT_RE = re.compile(r"^[A-Za-z0-9_~:-]{1,128}(\.[A-Za-z0-9_~:-]{1,128}){0,15}$")
_MAX_DLQ_SUBJECT_LEN: Final[int] = 512

_SIMPLE_LEGACY_CLASS_RULES: Final[tuple[tuple[tuple[str, ...], str], ...]] = (
    (("notification_id", "urgency"), "UserNotification"),
    (("delivered_at", "delivery_via"), "DeliveryReceipt"),
    (("steering_type",), "TaskSteering"),
    (("task_query_id",), "TaskQuery"),
    (("schedule_id",), "ScheduledMessage"),
    (("task_id", "task_type"), "Task"),
)
_RESULT_INDICATOR_KEYS: Final[tuple[str, ...]] = ("status", "result_type")
_REQUEST_RESULT_CLASS_RULES: Final[tuple[tuple[tuple[str, ...], str, str], ...]] = (
    (
        ("credential_request_id", "collection_id", "credential_collection_id"),
        "SecureCredentialCollectionRequest",
        "SecureCredentialCollectionResult",
    ),
    (("signup_request_id",), "SignupAutomationRequest", "SignupAutomationResult"),
    (("setup_request_id",), "ToolSetupRequestV1", "ToolSetupResultV1"),
)


def classify_legacy_work_message(raw_bytes: bytes) -> str:
    """Return a validated class label for a remaining message in ``<prefix>_WORK``.

    Stage 7 deletes ``<prefix>_WORK`` completely, so every remaining message in the stream —
    including ``ScheduledMessage``, delegated ``Task``, retired command envelopes, unknown
    classes, and unreadable or malformed bytes — is drained into ``UA1_DLQ_<team>`` with
    ``reason="upgrade_old_format"``.

    Security invariants:
    - Untrusted bytes are parsed at most once with ``_safe_parse_json_object`` (size-capped
      to ``_MAX_UNTRUSTED_PARSE_BYTES`` and catching ``RecursionError``).
    - ``msg_content.message_class`` is accepted only when validated by
      ``extract_old_envelope_summary``; untrusted free text never flows into notices or logs.
    """

    summary = extract_old_envelope_summary(raw_bytes)
    if summary is not None and summary.message_class:
        return summary.message_class
    parsed = _safe_parse_json_object(raw_bytes)
    if parsed is None:
        return "unreadable"
    return _infer_legacy_message_class(parsed) or "unknown"


def _infer_legacy_message_class(parsed: Mapping[str, Any]) -> str | None:
    content = parsed.get("msg_content")
    if not isinstance(content, Mapping):
        return None
    if "automation_id" in content or "automation_type" in content:
        return "AutomationMessage"
    for required_keys, class_name in _SIMPLE_LEGACY_CLASS_RULES:
        if all(key in content for key in required_keys):
            return class_name
    has_result_key = any(key in content for key in _RESULT_INDICATOR_KEYS)
    for any_keys, req_class, res_class in _REQUEST_RESULT_CLASS_RULES:
        if any(key in content for key in any_keys):
            return res_class if has_result_key else req_class
    return None


def _sanitize_dlq_original_subject(subject: str, *, prefix: str) -> str:
    raw = str(subject or "")
    if raw and len(raw) <= _MAX_DLQ_SUBJECT_LEN and _VALID_DLQ_SUBJECT_RE.fullmatch(raw):
        return raw
    fallback = f"{prefix}.invalid_legacy_subject"
    if len(fallback) > _MAX_DLQ_SUBJECT_LEN or not _VALID_DLQ_SUBJECT_RE.fullmatch(fallback):
        fallback = "legacy.invalid_legacy_subject"
    LOGGER.warning(
        "Sanitized non-conforming legacy work subject before writing dlq.notice. "
        "event=gateway_work_upgrade_subject_sanitized raw_len=%d fallback=%s",
        len(raw),
        fallback,
    )
    return fallback


@dataclass(frozen=True)
class _ScannedWorkMessage:
    seq: int
    subject: str
    raw_bytes: bytes
    stored_at: datetime
    message_class: str


def _parse_msg_time(raw_time: Any, fallback: datetime) -> datetime:
    if isinstance(raw_time, datetime):
        return _utc(raw_time)
    if isinstance(raw_time, str) and raw_time.strip():
        text = raw_time.strip()
        if text.endswith("Z"):
            text = text[:-1] + "+00:00"
        with contextlib.suppress(ValueError):
            return _utc(datetime.fromisoformat(text))
    return fallback


_SAFE_LEGACY_TOKEN_RE = re.compile(r"[^A-Za-z0-9_-]+")


def _legacy_subject_token(value: str) -> str:
    raw = str(value or "").strip()
    if not raw:
        return "_"
    token = _SAFE_LEGACY_TOKEN_RE.sub("_", raw).strip("_")
    return token or "_"


def _legacy_durable_name(value: str) -> str:
    return _legacy_subject_token(value).replace(".", "_").replace("*", "_").replace(">", "_")


def _legacy_prefix(team_id: str, subject_prefix: str | None) -> str:
    configured = str(subject_prefix or "").strip() or team_id
    return ".".join(_legacy_subject_token(part) for part in configured.split(".") if part)


def legacy_work_stream_name(team_id: str, subject_prefix: str | None = None) -> str:
    """Return the pre-protocol-1 ``<PREFIX>_WORK`` stream name matching the deleted NatsSubjectMapper."""

    return _legacy_durable_name(f"{_legacy_prefix(team_id, subject_prefix)}_WORK").upper()


def legacy_dead_letter_stream_name(team_id: str, subject_prefix: str | None = None) -> str:
    """Return the pre-protocol-1 ``<PREFIX>_DEAD_LETTER`` stream name matching the deleted NatsSubjectMapper."""

    return _legacy_durable_name(f"{_legacy_prefix(team_id, subject_prefix)}_DEAD_LETTER").upper()


def _jetstream_context(nc: Any) -> Any:
    return nc.jetstream()


async def _jetstream_stream_info(js: Any, stream_name: str) -> Any:
    return await js.stream_info(stream_name)


async def _jetstream_next_message(
    js: Any,
    stream_name: str,
    *,
    seq: int,
    subject: str = ">",
) -> Any:
    return await js.get_msg(stream_name, seq=seq, subject=subject, next=True)


async def _jetstream_delete_message(js: Any, stream_name: str, seq: int) -> Any:
    try:
        return await js.delete_msg(stream_name, seq)
    except NotFoundError:
        LOGGER.debug(
            "Legacy work stream sequence was already absent during delete_msg. "
            "event=gateway_work_upgrade_seq_already_absent stream=%s seq=%d",
            stream_name,
            seq,
        )
        return None
    except APIError as exc:
        if getattr(exc, "err_code", None) in (JS_ERR_NO_MESSAGE_FOUND, JS_ERR_STREAM_NOT_FOUND):
            LOGGER.debug(
                "Legacy work stream sequence was already absent during delete_msg. "
                "event=gateway_work_upgrade_seq_already_absent stream=%s seq=%d err_code=%s",
                stream_name,
                seq,
                getattr(exc, "err_code", None),
            )
            return None
        raise


async def _jetstream_delete_consumer(js: Any, stream_name: str, consumer_name: str) -> Any:
    return await js.delete_consumer(stream_name, consumer_name)


async def _jetstream_stream_info_or_none(js: Any, stream_name: str) -> Any:
    try:
        return await _jetstream_stream_info(js, stream_name)
    except NotFoundError:
        return None
    except APIError as exc:
        if getattr(exc, "err_code", None) == JS_ERR_STREAM_NOT_FOUND:
            return None
        raise


async def _jetstream_stream_exists(js: Any, stream_name: str) -> bool:
    return (await _jetstream_stream_info_or_none(js, stream_name)) is not None


async def _jetstream_delete_stream(js: Any, stream_name: str) -> bool:
    """Delete ``stream_name`` if it exists; return True when deleted, False if already absent."""

    try:
        await js.delete_stream(stream_name)
    except NotFoundError:
        return False
    except APIError as exc:
        if getattr(exc, "err_code", None) == JS_ERR_STREAM_NOT_FOUND:
            return False
        raise
    LOGGER.info(
        "Deleted obsolete legacy JetStream stream during gateway-work upgrade. "
        "event=gateway_work_upgrade_stream_deleted stream=%s",
        stream_name,
    )
    return True


async def _scan_stream_messages(
    js: Any,
    *,
    stream_name: str,
    fallback_now: datetime,
    stream_info: Any = None,
) -> tuple[list[_ScannedWorkMessage], bool]:
    """Read ``stream_name`` and return ``(moved_messages, stream_exists)``."""

    info = stream_info
    if info is None:
        info = await _jetstream_stream_info_or_none(js, stream_name)
        if info is None:
            return [], False

    state = getattr(info, "state", None)
    first_seq = int(getattr(state, "first_seq", 0) or 0)
    last_seq = int(getattr(state, "last_seq", 0) or 0)
    msg_count = int(getattr(state, "messages", 0) or 0)
    if msg_count == 0 or last_seq < first_seq or last_seq == 0:
        return [], True

    moved: list[_ScannedWorkMessage] = []
    cursor = first_seq
    while cursor <= last_seq:
        try:
            raw_msg = await _jetstream_next_message(js, stream_name, seq=cursor, subject=">")
        except NotFoundError:
            break
        except APIError as exc:
            if getattr(exc, "err_code", None) == JS_ERR_NO_MESSAGE_FOUND:
                break
            raise
        msg_seq = int(getattr(raw_msg, "seq", cursor) or cursor)
        if msg_seq < cursor:
            break
        data = bytes(getattr(raw_msg, "data", b"") or b"")
        subject = str(getattr(raw_msg, "subject", "") or "")
        stored_at = _parse_msg_time(getattr(raw_msg, "time", None), fallback_now)
        msg_class = classify_legacy_work_message(data)
        moved.append(
            _ScannedWorkMessage(
                seq=msg_seq,
                subject=subject,
                raw_bytes=data,
                stored_at=stored_at,
                message_class=msg_class,
            )
        )
        cursor = msg_seq + 1
    return moved, True


async def _check_dlq_room(
    js: Any,
    *,
    team_id: str,
    moved_messages: Sequence[_ScannedWorkMessage],
    already_copied_seqs: frozenset[int] = frozenset(),
) -> None:
    """Verify ``UA1_DLQ_<team>`` has room for every moved message not already copied on a prior attempt."""

    if not moved_messages:
        return
    dlq_stream = f"UA1_DLQ_{team_id}"
    try:
        info = await _jetstream_stream_info(js, dlq_stream)
    except (NotFoundError, APIError) as exc:
        raise DeadLetterRoomInsufficientError(
            f"Cannot set aside {len(moved_messages)} old queued message(s): dead-letter stream "
            f"{dlq_stream} is not available ({exc}). Start the installation authority first so "
            f"{dlq_stream} exists, then run the upgrade again."
        ) from exc

    cfg = getattr(info, "config", None)
    state = getattr(info, "state", None)
    max_bytes = int(getattr(cfg, "max_bytes", -1) or -1)
    current_bytes = int(getattr(state, "bytes", 0) or 0)
    # Sequences recorded in the pending report were already written to UA1_DLQ_<team> before a
    # mid-drain crash; deterministic copy_id + max_msgs_per_subject=1 overwrites them in place
    # without consuming extra bytes, so do not double-count them on retry.
    uncopied = [m for m in moved_messages if m.seq not in already_copied_seqs]
    required_bytes = sum(
        (len(m.raw_bytes) if len(m.raw_bytes) <= MAX_FRAME_BYTES else 0) + _DLQ_NOTICE_OVERHEAD_BYTES
        for m in uncopied
    )
    if max_bytes > 0 and required_bytes > 0 and current_bytes + required_bytes > max_bytes:
        available = max(0, max_bytes - current_bytes)
        raise DeadLetterRoomInsufficientError(
            f"Cannot set aside {len(moved_messages)} old queued message(s) into {dlq_stream}: "
            f"need about {required_bytes:,} bytes, but only {available:,} bytes are free "
            f"(used {current_bytes:,} of {max_bytes:,} bytes). Increase transport.queues.max_bytes.dead_letter "
            f"or clear older dead letters, then start again. Nothing in the old work stream was changed."
        )


async def _delete_obsolete_lead_consumers(
    js: Any, *, work_stream: str, team_id: str, prefix: str
) -> int:
    """Delete the obsolete ``lead_<team>`` consumer(s) on ``<prefix>_WORK`` if present."""

    candidate_names = {
        _legacy_durable_name(f"{prefix}_lead_{team_id}"),
        _legacy_durable_name(f"{prefix}_{team_id}"),
        _legacy_durable_name(f"lead_{team_id}"),
        f"lead_{team_id}",
    }
    deleted = 0
    for consumer_name in sorted(candidate_names):
        try:
            await _jetstream_delete_consumer(js, work_stream, consumer_name)
            deleted += 1
            LOGGER.info(
                "Deleted obsolete pre-6a lead consumer on legacy work stream. "
                "event=gateway_work_upgrade_consumer_deleted stream=%s consumer=%s",
                work_stream,
                consumer_name,
            )
        except NotFoundError:
            continue
        except APIError as exc:
            if getattr(exc, "err_code", None) in (10014, JS_ERR_STREAM_NOT_FOUND):
                continue
            raise
    return deleted


async def _set_aside_scanned_work_messages(
    *,
    js: Any,
    setter: DeadLetterSetter,
    team_id: str,
    work_stream: str,
    prefix: str,
    moved_messages: Sequence[_ScannedWorkMessage],
    on_issue_set_aside: Callable[[GatewayWorkUpgradeIssue], None] | None = None,
) -> tuple[int, list[GatewayWorkUpgradeIssue]]:
    issues: list[GatewayWorkUpgradeIssue] = []
    set_aside_count = 0
    for msg in moved_messages:
        safe_subject = _sanitize_dlq_original_subject(msg.subject, prefix=prefix)
        result = await setter.set_aside(
            raw_bytes=msg.raw_bytes,
            reason="upgrade_old_format",
            original_subject=safe_subject,
            original_stream=work_stream,
            original_stream_sequence=msg.seq,
            deliveries=0,
            stored_at=msg.stored_at,
            team=team_id,
        )
        summary = extract_old_envelope_summary(msg.raw_bytes)
        parts = [f"class={msg.message_class}", f"copy_id={result.copy_id[:16]}"]
        if summary is not None and summary.task_id:
            parts.append(f"task_id={summary.task_id}")
        if summary is not None and summary.request_id:
            parts.append(f"request_id={summary.request_id}")
        issue = GatewayWorkUpgradeIssue(
            category="queued_message_set_aside",
            table=work_stream,
            record_id=f"seq:{msg.seq}",
            reason="upgrade_old_format",
            detail=", ".join(parts) + " (ask the person to send it again if still needed)",
        )
        # Persist the pending notice BEFORE deleting from <prefix>_WORK so a mid-drain crash
        # cannot lose the administrator notice for a sequence that is no longer in the stream.
        if on_issue_set_aside is not None:
            on_issue_set_aside(issue)
        # Delete the exact sequence ONLY after set-aside and pending-report persistence succeeded.
        await _jetstream_delete_message(js, work_stream, msg.seq)
        set_aside_count += 1
        issues.append(issue)
        LOGGER.info(
            "Set aside obsolete queued gateway-work message from legacy stream into UA1_DLQ. "
            "event=gateway_work_upgrade_message_set_aside stream=%s seq=%d subject=%s "
            "message_class=%s copy_id=%s raw_stored=%s",
            work_stream,
            msg.seq,
            safe_subject,
            msg.message_class,
            result.copy_id,
            result.raw_stored,
        )
    return set_aside_count, issues


async def _delete_legacy_streams(
    js: Any,
    *,
    work_stream: str,
    dead_letter_stream: str,
    work_exists: bool,
    dead_letter_exists: bool,
) -> int:
    deleted_streams = 0
    if work_exists and await _jetstream_delete_stream(js, work_stream):
        deleted_streams += 1
    if dead_letter_exists and await _jetstream_delete_stream(js, dead_letter_stream):
        deleted_streams += 1
    return deleted_streams


async def _drain_and_delete_legacy_streams(
    *,
    js: Any,
    dlq_js: Any = None,
    setter_factory: Callable[[], Any],
    team_id: str,
    subject_prefix: str | None,
    now: datetime,
    on_issue_set_aside: Callable[[GatewayWorkUpgradeIssue], None] | None = None,
    already_copied_seqs: frozenset[int] = frozenset(),
) -> tuple[int, int, int, list[GatewayWorkUpgradeIssue]]:
    """Shared Stage-7 drain state machine for both unit tests and live upgrades (C04/C13).

    Checks both ``<prefix>_WORK`` and ``<prefix>_DEAD_LETTER`` first; returns zeros without
    invoking ``setter_factory`` when neither exists. Scans ``<prefix>_WORK`` using the single
    fetched ``stream_info``; only when messages are found, checks ``UA1_DLQ_<team>`` room
    (against ``dlq_js`` when draining a pre-0.10 ``$G`` store into the operator-mode account),
    awaits ``setter_factory()``, and sets aside + persists each pending notice before
    ``delete_msg``. Finally deletes obsolete ``lead_<team>`` consumers and deletes both
    legacy streams.
    """

    prefix = _legacy_prefix(team_id, subject_prefix)
    work_stream = legacy_work_stream_name(team_id, subject_prefix)
    dead_letter_stream = legacy_dead_letter_stream_name(team_id, subject_prefix)

    work_info = await _jetstream_stream_info_or_none(js, work_stream)
    work_exists = work_info is not None
    dead_letter_exists = await _jetstream_stream_exists(js, dead_letter_stream)
    if not work_exists and not dead_letter_exists:
        return 0, 0, 0, []

    moved_messages: list[_ScannedWorkMessage] = []
    if work_exists:
        moved_messages, work_exists = await _scan_stream_messages(
            js, stream_name=work_stream, stream_info=work_info, fallback_now=now
        )

    set_aside_count = 0
    issues: list[GatewayWorkUpgradeIssue] = []
    if moved_messages:
        await _check_dlq_room(
            dlq_js if dlq_js is not None else js,
            team_id=team_id,
            moved_messages=moved_messages,
            already_copied_seqs=already_copied_seqs,
        )
        setter = await setter_factory()
        set_aside_count, issues = await _set_aside_scanned_work_messages(
            js=js,
            setter=setter,
            team_id=team_id,
            work_stream=work_stream,
            prefix=prefix,
            moved_messages=moved_messages,
            on_issue_set_aside=on_issue_set_aside,
        )

    # Explicitly delete obsolete lead consumers before deleting work_stream so upgrade counts
    # and logs accurately report obsolete_consumers_deleted.
    deleted_consumers = (
        await _delete_obsolete_lead_consumers(
            js, work_stream=work_stream, team_id=team_id, prefix=prefix
        )
        if work_exists
        else 0
    )
    deleted_streams = await _delete_legacy_streams(
        js,
        work_stream=work_stream,
        dead_letter_stream=dead_letter_stream,
        work_exists=work_exists,
        dead_letter_exists=dead_letter_exists,
    )
    return set_aside_count, deleted_consumers, deleted_streams, issues


async def drain_legacy_work_stream_with_host(
    *,
    js: Any,
    setter: DeadLetterSetter,
    team_id: str,
    subject_prefix: str | None,
    now: datetime | None = None,
    on_issue_set_aside: Callable[[GatewayWorkUpgradeIssue], None] | None = None,
    already_copied_seqs: frozenset[int] = frozenset(),
) -> tuple[int, int, int, list[GatewayWorkUpgradeIssue]]:
    """Drain every remaining message from ``<prefix>_WORK`` into ``UA1_DLQ_<team>`` and delete both legacy streams.

    Returns ``(set_aside_count, deleted_consumer_count, legacy_streams_deleted, issues)``.
    """

    moment = _utc(now) if now is not None else datetime.now(timezone.utc)

    async def _use_existing_setter() -> DeadLetterSetter:
        return setter

    return await _drain_and_delete_legacy_streams(
        js=js,
        setter_factory=_use_existing_setter,
        team_id=team_id,
        subject_prefix=subject_prefix,
        now=moment,
        on_issue_set_aside=on_issue_set_aside,
        already_copied_seqs=already_copied_seqs,
    )


def _resolve_legacy_global_jetstream_dir(
    config: "GatewayInstanceConfig",
    *,
    bundled_nats_store_dir: Path | None = None,
) -> Path | None:
    """Return ``<bundled_nats_store_dir>/jetstream/$G`` if a pre-0.10 bundled global-account store exists (F2)."""

    from runtime_settings.instance_secrets import uses_local_nats_endpoint
    from ua_kernel.nats_service_config import BUNDLED_NATS_STORE_DIR_ENV, resolve_nats_service_root

    store_dir = bundled_nats_store_dir
    if store_dir is None:
        raw_env = str(os.environ.get(BUNDLED_NATS_STORE_DIR_ENV) or "").strip()
        if raw_env:
            store_dir = Path(raw_env).expanduser()
        elif uses_local_nats_endpoint(config, os.environ):
            store_dir = resolve_nats_service_root(os.environ) / "data"
    if store_dir is None:
        return None
    legacy_dir = store_dir / "jetstream" / "$G"
    if legacy_dir.is_symlink() or not legacy_dir.is_dir():
        return None
    return legacy_dir


def _pick_free_loopback_port() -> int:
    import socket

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


async def _read_log_tail(log_path: Path, limit: int = 400) -> str:
    if not log_path.exists():
        return ""
    text = await asyncio.to_thread(log_path.read_text, encoding="utf-8", errors="replace")
    return text.strip()[-limit:]


async def _wait_for_temporary_legacy_nats_ready(
    *,
    proc: Any,
    log_path: Path,
    deadline: float,
    poll_interval_seconds: float = 0.05,
) -> None:
    """Wait until the temporary pre-0.10 NATS drain server logs listening and ready for its own PID (C05, F4)."""

    from ua_kernel.nats_service_config import (
        NATS_LISTENING_MARKER,
        NATS_PORT_TAKEN_RE,
        NATS_READY_MARKER,
        read_nats_startup_output,
    )

    loop = asyncio.get_running_loop()
    pid = int(getattr(proc, "pid", 0) or 0)
    while True:
        code = proc.poll()
        output = await asyncio.to_thread(read_nats_startup_output, log_path, 0, pid) if log_path.exists() else ""
        if code is not None:
            taken = NATS_PORT_TAKEN_RE.search(output)
            if taken is not None:
                raise RuntimeError(
                    f"Temporary pre-0.10 NATS drain server exited early (code={code}): "
                    f"address {taken.group(1)} is already in use"
                )
            detail = await _read_log_tail(log_path)
            raise RuntimeError(f"Temporary pre-0.10 NATS drain server exited early (code={code}): {detail}")
        if NATS_LISTENING_MARKER in output and NATS_READY_MARKER in output and proc.poll() is None:
            return
        remaining = deadline - loop.time()
        if remaining <= 0:
            detail = await _read_log_tail(log_path)
            suffix = f": {detail}" if detail else ""
            raise RuntimeError(f"Temporary pre-0.10 NATS drain server did not become ready in time{suffix}")
        await asyncio.sleep(min(poll_interval_seconds, remaining))


async def _connect_temporary_legacy_nats(
    *,
    proc: Any,
    port: int,
    token: str,
    log_path: Path,
    timeout_seconds: float = 15.0,
    poll_interval_seconds: float = 0.05,
) -> Any:
    """Wait for temporary pre-0.10 NATS readiness via its own startup log, then connect quietly (A4, C05, F4)."""

    import nats

    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout_seconds
    await _wait_for_temporary_legacy_nats_ready(
        proc=proc,
        log_path=log_path,
        deadline=deadline,
        poll_interval_seconds=poll_interval_seconds,
    )

    connected = False

    async def _error_cb(exc: Exception) -> None:
        if not connected:
            LOGGER.debug("Temporary pre-0.10 NATS drain client startup error while connecting: %s", exc)
            return
        LOGGER.warning(
            "Temporary pre-0.10 NATS drain client error after connect. "
            "event=gateway_work_upgrade_legacy_nats_error error=%s",
            exc,
        )

    last_err: Exception | None = None
    while True:
        if proc.poll() is not None:
            detail = await _read_log_tail(log_path)
            raise RuntimeError(
                f"Temporary pre-0.10 NATS drain server exited early (code={proc.returncode}): {detail}"
            )
        remaining = deadline - loop.time()
        if remaining <= 0:
            detail = await _read_log_tail(log_path)
            suffix = f" (log: {detail})" if detail else ""
            raise RuntimeError(
                f"Temporary pre-0.10 NATS drain server did not accept connections: {last_err}{suffix}"
            ) from last_err
        try:
            legacy_nc = await asyncio.wait_for(
                nats.connect(
                    servers=[f"nats://127.0.0.1:{port}"],
                    token=token,
                    allow_reconnect=False,
                    max_reconnect_attempts=1,
                    reconnect_time_wait=0.05,
                    connect_timeout=max(0.1, min(1.0, remaining)),
                    error_cb=_error_cb,
                ),
                timeout=max(0.1, min(1.5, remaining)),
            )
            connected = True
            return legacy_nc
        except Exception as exc:
            last_err = exc
            remaining = deadline - loop.time()
            if remaining <= 0:
                detail = await _read_log_tail(log_path)
                suffix = f" (log: {detail})" if detail else ""
                raise RuntimeError(
                    f"Temporary pre-0.10 NATS drain server did not accept connections: {last_err}{suffix}"
                ) from exc
            await asyncio.sleep(min(poll_interval_seconds, remaining))


def _stop_temporary_nats(
    process: Any,
    *,
    logger: logging.Logger,
    terminate_seconds: float = 10.0,
    kill_seconds: float = 5.0,
) -> None:
    """Stop and reap the temporary pre-0.10 drain ``nats-server`` started by this module."""
    import subprocess

    if process.poll() is not None:
        return
    logger.info("Stopping temporary pre-0.10 NATS drain server. event=local_nats_stop pid=%s", process.pid)
    process.terminate()
    try:
        process.wait(timeout=terminate_seconds)
        return
    except subprocess.TimeoutExpired:
        logger.warning(
            "Temporary pre-0.10 NATS drain server did not stop within %g seconds of SIGTERM; killing it. "
            "event=local_nats_stop_killed pid=%s",
            terminate_seconds,
            process.pid,
        )
    process.kill()
    try:
        process.wait(timeout=kill_seconds)
    except subprocess.TimeoutExpired:
        logger.error(
            "Temporary pre-0.10 NATS drain server did not exit within %g seconds of SIGKILL. "
            "event=local_nats_stop_unreaped pid=%s",
            kill_seconds,
            process.pid,
        )


async def _drain_bundled_legacy_global_account(
    *,
    legacy_g_dir: Path,
    dlq_js: Any,
    setter_factory: Callable[[], Any],
    team_id: str,
    subject_prefix: str | None,
    now: datetime,
    on_issue_set_aside: Callable[[GatewayWorkUpgradeIssue], None] | None = None,
    already_copied_seqs: frozenset[int] = frozenset(),
) -> tuple[int, int, int, list[GatewayWorkUpgradeIssue]]:
    """Mount a pre-0.10 bundled ``jetstream/$G`` store on an authenticated ephemeral loopback nats-server and drain it (F2)."""

    import secrets
    import shutil
    import subprocess
    import tempfile

    from custom_transport.protocol1.private_files import write_private_file
    from env_secrets import PROCESS_NATS, environment_for

    streams_dir = legacy_g_dir / "streams"
    has_streams = streams_dir.is_dir() and not streams_dir.is_symlink() and any(streams_dir.iterdir())
    if not has_streams:
        shutil.rmtree(legacy_g_dir)
        LOGGER.info(
            "Removed empty retired pre-0.10 bundled NATS $G JetStream directory. "
            "event=gateway_work_upgrade_legacy_global_account_removed path=%s",
            legacy_g_dir,
        )
        return 0, 0, 0, []

    nats_bin = shutil.which("nats-server")
    if nats_bin is None:
        raise RuntimeError(
            f"Pre-0.10 bundled NATS JetStream data exists at {legacy_g_dir}, but nats-server is not on PATH "
            "to drain it into UA1_DLQ."
        )

    set_aside = 0
    deleted_consumers = 0
    deleted_streams = 0
    issues: list[GatewayWorkUpgradeIssue] = []

    with tempfile.TemporaryDirectory(prefix="ua-stage7-legacy-g-") as tmp_root_raw:
        tmp_root = Path(tmp_root_raw)
        os.chmod(tmp_root, 0o700)
        staged_store = tmp_root / "data"
        staged_g = staged_store / "jetstream" / "$G"
        shutil.copytree(legacy_g_dir, staged_g, symlinks=False)

        one_time_token = secrets.token_urlsafe(32)
        port = _pick_free_loopback_port()
        conf_path = tmp_root / "legacy-drain.conf"
        conf_payload = {
            "host": "127.0.0.1",
            "port": port,
            "authorization": {"token": one_time_token},
            "jetstream": {"store_dir": str(staged_store)},
        }
        write_private_file(conf_path, (json.dumps(conf_payload, indent=2) + "\n").encode("utf-8"))

        log_path = tmp_root / "legacy-drain.log"
        log_handle = log_path.open("wb")
        proc: subprocess.Popen[bytes] | None = None
        legacy_nc: Any = None
        try:
            proc = subprocess.Popen(
                [nats_bin, "-c", str(conf_path)],
                env=environment_for(PROCESS_NATS, os.environ),
                stdout=log_handle,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        finally:
            log_handle.close()

        try:
            legacy_nc = await _connect_temporary_legacy_nats(
                proc=proc,
                port=port,
                token=one_time_token,
                log_path=log_path,
            )

            legacy_js = _jetstream_context(legacy_nc)
            set_aside, deleted_consumers, deleted_streams, issues = await _drain_and_delete_legacy_streams(
                js=legacy_js,
                dlq_js=dlq_js,
                setter_factory=setter_factory,
                team_id=team_id,
                subject_prefix=subject_prefix,
                now=now,
                on_issue_set_aside=on_issue_set_aside,
                already_copied_seqs=already_copied_seqs,
            )
        finally:
            if legacy_nc is not None:
                with contextlib.suppress(Exception):
                    await legacy_nc.close()
            if proc is not None:
                _stop_temporary_nats(proc, logger=LOGGER)

    # Remove the retired $G directory only after every legacy message was durably set aside and persisted.
    shutil.rmtree(legacy_g_dir)
    LOGGER.info(
        "Drained and removed retired pre-0.10 bundled NATS $G JetStream directory. "
        "event=gateway_work_upgrade_legacy_global_account_removed path=%s set_aside=%d "
        "deleted_consumers=%d deleted_streams=%d",
        legacy_g_dir,
        set_aside,
        deleted_consumers,
        deleted_streams,
    )
    return set_aside, deleted_consumers, deleted_streams, issues


async def _drain_legacy_work_stream_live(
    config: "GatewayInstanceConfig",
    *,
    now: datetime,
    on_issue_set_aside: Callable[[GatewayWorkUpgradeIssue], None] | None = None,
    already_copied_seqs: frozenset[int] = frozenset(),
    bundled_nats_store_dir: Path | None = None,
) -> tuple[int, int, int, list[GatewayWorkUpgradeIssue]]:
    """Connect briefly to NATS to drain ``<prefix>_WORK`` and delete both legacy streams.

    Under operator-mode NATS, authenticates with a short-lived least-privilege Stage-7 upgrade JWT
    on its own ephemeral inbox ``_INBOX.upgrade-gw-<hex>.>`` (SEC-04), drains any pre-0.10 bundled
    ``jetstream/$G`` store into ``UA1_DLQ_<team>`` before removing ``$G`` (F2/F5-01), and also
    drains any legacy streams present in the installation account.
    """

    import secrets
    import tempfile

    from custom_transport.nats_adapter import (
        NatsJwtCredentialSource,
        NatsTransportAdapter,
        nats_transport_config_from_settings,
    )
    from custom_transport.protocol1.bootstrap import read_bundle
    from custom_transport.protocol1.host_keys import load_host_keys
    from custom_transport.protocol1.identity import HostIdentity
    from custom_transport.protocol1.joining import AUTHORITY_RUNTIME
    from custom_transport.protocol1.live import LiveHost
    from custom_transport.protocol1.nats_jwt import NatsSigningKey
    from custom_transport.protocol1.nats_operator import (
        account_signing_keys_path,
        load_nats_account_signing_keys,
        sign_gateway_work_upgrade_jwt,
    )
    from custom_transport.protocol1.trust_state import PersistentTrustStore

    team_id = str(config.manager.team_id)
    transport = config.transport
    servers = list(transport.nats_servers or ([transport.nats_url] if transport.nats_url else []))
    if not servers:
        return 0, 0, 0, []

    if not account_signing_keys_path(config.layout).exists():
        raise RuntimeError(
            "NATS operator-mode account signing keys are missing "
            f"({account_signing_keys_path(config.layout)}); refusing unauthenticated gateway-work upgrade."
        )
    signing_keys = load_nats_account_signing_keys(config.layout)
    upgrade_runtime = f"upgrade-gw-{secrets.token_hex(6)}"
    work_stream = legacy_work_stream_name(team_id, transport.subject_prefix)
    dead_letter_stream = legacy_dead_letter_stream_name(team_id, transport.subject_prefix)
    upgrade_user_key = NatsSigningKey.generate("user")
    upgrade_jwt, _exp = sign_gateway_work_upgrade_jwt(
        signing_keys,
        team_id=team_id,
        work_stream=work_stream,
        dead_letter_stream=dead_letter_stream,
        upgrade_runtime=upgrade_runtime,
        user_public_key=upgrade_user_key.public_key,
        lifetime_seconds=300,
    )
    credential_source = NatsJwtCredentialSource(upgrade_jwt, upgrade_user_key)

    cfg = nats_transport_config_from_settings(
        transport,
        servers=servers,
        name=f"{config.instance_name}-gateway-work-upgrade",
        jetstream_enabled=True,
        credential_source=credential_source,
        reply_inbox_runtime=upgrade_runtime,
    )
    adapter = NatsTransportAdapter(
        config=cfg,
        team_id=team_id,
        logger=LOGGER,
    )
    await adapter.connect()
    temp_trust_dir: tempfile.TemporaryDirectory[str] | None = None
    cached_setter: DeadLetterSetter | None = None
    try:
        js = _jetstream_context(adapter.nats_connection)

        async def _build_live_setter() -> DeadLetterSetter:
            nonlocal temp_trust_dir, cached_setter
            if cached_setter is not None:
                return cached_setter
            bundle_now = read_bundle(config.layout.trust_bootstrap_path)
            temp_trust_dir = tempfile.TemporaryDirectory(prefix="ua-stage7-trust-")
            trust = PersistentTrustStore.open(bundle_now, Path(temp_trust_dir.name), now)
            certs = trust.store.certificates_of_runtime(bundle_now.installation, AUTHORITY_RUNTIME)
            if not certs:
                raise RuntimeError(
                    f"Bootstrap bundle {config.layout.trust_bootstrap_path} does not hold an active "
                    f"{AUTHORITY_RUNTIME!r} certificate for Stage-7 dead-letter signing."
                )
            auth_keys = load_host_keys(config.layout, AUTHORITY_RUNTIME)
            live = LiveHost(
                adapter.nats_connection,
                HostIdentity(auth_keys, certs[-1]),
                trust,
                logger=LOGGER,
            )
            cached_setter = DeadLetterSetter(live, logger=LOGGER)
            return cached_setter

        total_set_aside = 0
        total_consumers = 0
        total_streams = 0
        all_issues: list[GatewayWorkUpgradeIssue] = []

        legacy_g_dir = _resolve_legacy_global_jetstream_dir(
            config, bundled_nats_store_dir=bundled_nats_store_dir
        )
        if legacy_g_dir is not None:
            g_aside, g_cons, g_streams, g_issues = await _drain_bundled_legacy_global_account(
                legacy_g_dir=legacy_g_dir,
                dlq_js=js,
                setter_factory=_build_live_setter,
                team_id=team_id,
                subject_prefix=transport.subject_prefix,
                now=now,
                on_issue_set_aside=on_issue_set_aside,
                already_copied_seqs=already_copied_seqs,
            )
            total_set_aside += g_aside
            total_consumers += g_cons
            total_streams += g_streams
            all_issues.extend(g_issues)

        a_aside, a_cons, a_streams, a_issues = await _drain_and_delete_legacy_streams(
            js=js,
            setter_factory=_build_live_setter,
            team_id=team_id,
            subject_prefix=transport.subject_prefix,
            now=now,
            on_issue_set_aside=on_issue_set_aside,
            already_copied_seqs=already_copied_seqs,
        )
        total_set_aside += a_aside
        total_consumers += a_cons
        total_streams += a_streams
        all_issues.extend(a_issues)
        return total_set_aside, total_consumers, total_streams, all_issues
    finally:
        if temp_trust_dir is not None:
            temp_trust_dir.cleanup()
        with contextlib.suppress(Exception):
            await adapter.close()


# ---------------------------------------------------------------------------
# Durable administrator report & upgrade marker
# ---------------------------------------------------------------------------


def _issue_key(issue: GatewayWorkUpgradeIssue) -> tuple[str, str, str, str, str]:
    return (issue.category, issue.table, issue.record_id, issue.reason, issue.detail)


def _merge_issues(
    existing: Sequence[GatewayWorkUpgradeIssue],
    new: Sequence[GatewayWorkUpgradeIssue],
) -> list[GatewayWorkUpgradeIssue]:
    seen: set[tuple[str, str, str, str, str]] = set()
    merged: list[GatewayWorkUpgradeIssue] = []
    for item in (*existing, *new):
        key = _issue_key(item)
        if key not in seen:
            seen.add(key)
            merged.append(item)
    return merged


def _load_pending_report(path: Path, team_id: str) -> list[GatewayWorkUpgradeIssue]:
    try:
        body = json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, OSError, ValueError):
        return []
    if not isinstance(body, dict) or body.get("team_id") != team_id:
        return []
    raw_issues = body.get("issues")
    if not isinstance(raw_issues, list):
        return []
    loaded: list[GatewayWorkUpgradeIssue] = []
    for item in raw_issues:
        if not isinstance(item, Mapping):
            continue
        category = item.get("category")
        if category not in GATEWAY_WORK_UPGRADE_ISSUE_CATEGORIES:
            continue
        loaded.append(
            GatewayWorkUpgradeIssue(
                category=category,
                table=str(item.get("table") or ""),
                record_id=str(item.get("record_id") or ""),
                reason=str(item.get("reason") or ""),
                detail=str(item.get("detail") or ""),
            )
        )
    return loaded


def _write_pending_report(
    path: Path,
    *,
    team_id: str,
    issues: Sequence[GatewayWorkUpgradeIssue],
    now: datetime,
) -> None:
    from ua_kernel.atomic_io import atomic_write_bytes

    body = {
        "team_id": team_id,
        "recorded_at": now.isoformat(),
        "issues": [
            {
                "category": item.category,
                "table": item.table,
                "record_id": item.record_id,
                "reason": item.reason,
                "detail": item.detail,
            }
            for item in issues
        ],
    }
    atomic_write_bytes(path, (json.dumps(body, indent=2) + "\n").encode("utf-8"))


def _remove_pending_report(path: Path) -> None:
    with contextlib.suppress(FileNotFoundError):
        path.unlink()


def _marker_state_for_team(path: Path, team_id: str) -> tuple[int, bool]:
    """Return ``(completed_stage, nats_checked)`` for ``team_id`` (``(0, False)`` if absent/other team)."""

    try:
        body = json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, OSError, ValueError):
        return 0, False
    if not isinstance(body, dict) or body.get("team_id") != team_id:
        return 0, False
    raw_stage = body.get("stage", 1)
    try:
        stage = max(1, int(raw_stage))
    except (TypeError, ValueError):
        stage = 1
    if stage < CURRENT_UPGRADE_STAGE:
        return stage, False
    return stage, bool(body.get("nats_checked", True))


def _marker_stage_for_team(path: Path, team_id: str) -> int:
    """Return the completed upgrade stage for ``team_id`` (0 if absent/other team, 1 for step-6a markers)."""

    stage, _nats_checked = _marker_state_for_team(path, team_id)
    return stage


def _marker_matches_team(path: Path, team_id: str) -> bool:
    stage, nats_checked = _marker_state_for_team(path, team_id)
    return stage >= CURRENT_UPGRADE_STAGE and nats_checked


def _write_marker(
    path: Path,
    *,
    team_id: str,
    counts: GatewayWorkUpgradeCounts,
    now: datetime,
    nats_checked: bool = True,
) -> None:
    from ua_kernel.atomic_io import atomic_write_bytes
    from release_version import release_version

    body = {
        "upgraded_at": now.isoformat(),
        "version": release_version(),
        "team_id": team_id,
        "stage": CURRENT_UPGRADE_STAGE,
        "nats_checked": bool(nats_checked),
        "counts": counts.as_dict(),
    }
    atomic_write_bytes(path, (json.dumps(body, indent=2) + "\n").encode("utf-8"))


def _report_issues(
    manager_storage: StorageSettings | None,
    *,
    team_id: str,
    issues: Sequence[GatewayWorkUpgradeIssue],
    now: datetime,
) -> bool:
    if not issues or manager_storage is None:
        return False
    sections: list[tuple[str, list[GatewayWorkUpgradeIssue]]] = [
        ("Old queued messages set aside in UA1_DLQ (send again if needed)", [
            i for i in issues if i.category == "queued_message_set_aside"
        ]),
        ("Records with chat fields that had no session_key or delivery_ref", [
            i for i in issues if i.category == "unconvertible_chat_fields"
        ]),
        ("Legacy local attachment records missing a valid digest", [
            i for i in issues if i.category == "legacy_attachment"
        ]),
        ("Obsolete deferred messages removed", [
            i for i in issues if i.category == "deferred_message_removed"
        ]),
        ("Historical settled handback rows that could not be converted", [
            i for i in issues if i.category == "invalid_settled_handback"
        ]),
    ]
    summary_lines = [
        "The first start after upgrading to protocol 1 gateway work found records or old queued "
        "messages that could not carry over automatically:"
    ]
    for heading, group in sections:
        if not group:
            continue
        summary_lines.append("")
        summary_lines.append(f"{heading} ({len(group)}):")
        for item in group[:30]:
            extra = f" [{item.detail}]" if item.detail else ""
            summary_lines.append(f"- {item.table} {item.record_id}{extra}: {item.reason}")
        if len(group) > 30:
            summary_lines.append(f"- ... and {len(group) - 30} more (see startup logs).")

    fingerprint = hashlib.sha256(
        json.dumps([(i.category, i.table, i.record_id, i.reason) for i in issues], sort_keys=True).encode("utf-8")
    ).hexdigest()[:24]
    title = f"Gateway work upgrade: {len(issues)} item(s) need attention"
    notice = AccessNoticeV1(
        notice_id=f"gateway_work_upgrade:{team_id}:{fingerprint}"[:120],
        team_id=team_id,
        kind=AccessNoticeKind.GATEWAY_WORK_UPGRADE,
        recipient_roles=(PERSON_ROLE_ADMIN,),
        title=title[:400],
        summary="\n".join(summary_lines)[:4000],
        created_at_utc=now,
    )
    try:
        AccessRepository(manager_storage).create_notice_if_absent(notice)
        return True
    except Exception as exc:
        LOGGER.exception(
            "Could not store the gateway-work upgrade notice for administrators; keeping the pending "
            "report for the next start. event=gateway_work_upgrade_notice_failed team_id=%s",
            team_id,
        )
        raise RuntimeError(
            f"Could not store the gateway-work upgrade notice for administrators ({exc}); "
            "the pending report was kept so the next start will retry."
        ) from exc


# ---------------------------------------------------------------------------
# Entry points
# ---------------------------------------------------------------------------


def gateway_work_upgrade_done(config: "GatewayInstanceConfig") -> bool:
    """Whether ``InstanceLayout.gateway_work_upgrade_path`` records completion for the current team."""

    return _marker_matches_team(config.layout.gateway_work_upgrade_path, str(config.manager.team_id))


def has_pending_gateway_work_report(config: "GatewayInstanceConfig") -> bool:
    """Whether a previous gateway-work upgrade left an undelivered administrator report."""

    return bool(
        _load_pending_report(
            config.layout.gateway_work_pending_report_path,
            str(config.manager.team_id),
        )
    )


def has_existing_instance_state(
    config: "GatewayInstanceConfig", *, env: Mapping[str, str] | None = None
) -> bool:
    """Whether this instance already has persisted databases, trust files, or a prior upgrade marker.

    A fresh instance has no existing database state, no pre-existing
    ``trust/expected-hosts.json``, and no prior ``state/upgrades/gateway-work.json`` marker, so
    it writes ``state/upgrades/gateway-work.json`` without touching NATS. An existing/upgraded
    instance runs ``assistant_cli.py upgrade gateway-work`` after ``installation-authority`` is
    ready so both stored records and ``<prefix>_WORK`` are checked.
    """

    if config.layout.trust_expected_hosts_path.is_file():
        return True
    if config.layout.gateway_work_upgrade_path.is_file():
        return True
    source_env = os.environ if env is None else env
    probe_tables = (
        "active_task_runtime",
        "active_task_runtime_records",
        "retired_task_runtime",
        "agent_deferred_messages",
        "worker_task_handbacks",
        "scheduled_messages",
        "scheduled_run_problems",
        "schedule_worker_bindings",
        "completed_tasks",
        "conversation_task_links",
        "person_held_rows",
        "pinned_memory_facts_active",
        "pinned_memory_fact_events",
        "gateway_held_guidance",
        "gateway_deliveries",
        "gateway_questions",
        "gateway_sessions",
        "gateway_requests",
        "access_people",
    )
    for _role, storage in _distinct_storages(config, env=source_env):
        connect = _open_connection_if_exists(storage)
        if connect is None:
            continue
        dialect = _dialect_for(storage)
        with connect() as conn:
            for table in probe_tables:
                if not _table_exists(conn, dialect, table):
                    continue
                if conn.execute(f"SELECT 1 FROM {table} LIMIT 1").fetchone() is not None:
                    return True
    return False


def _ensure_gateway_scheduled_targets_table(conn: Any, dialect: SqlDialect) -> None:
    begin_schema_setup(conn, "storage.gateway_state_repository")
    if not _table_exists(conn, dialect, "gateway_scheduled_targets"):
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS gateway_scheduled_targets (
                scheduled_job_id TEXT PRIMARY KEY,
                session_key TEXT NOT NULL,
                conversation_id TEXT,
                owner_canonical_user_id TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )


def _convert_worker_task_handbacks(conn: Any, dialect: SqlDialect, ctx: _UpgradeContext) -> None:
    """Convert ``worker_task_handbacks`` rows from legacy ``WorkerTaskHandbackV1`` to ``WorkerHandbackRecord``.

    Converts legacy attachment/chat fields, removes obsolete ``message_class``, and explicitly
    accepts settled handbacks (``status != 'received'``) whose ``worker_agent_id`` exceeds 32
    characters (Decision 105). For a settled historical row that still fails validation, records
    a plain-language upgrade issue and continues; fails only for an unsettled ``received`` row
    that the team lead still has to act on (C23). Idempotent across repeated runs on SQLite and
    PostgreSQL.
    """

    from custom_messages.contracts.worker_handback_v1 import WorkerHandbackRecord
    from storage.worker_handback_repository import (
        HANDBACK_STATUS_INVALID_SETTLED,
        HANDBACK_STATUS_RECEIVED,
        PENDING_CLOSE_TO_CLOSED,
    )

    if not _table_exists(conn, dialect, "worker_task_handbacks"):
        return
    existing_cols = _table_columns(conn, dialect, "worker_task_handbacks")
    if "payload_json" not in existing_cols:
        return
    p = dialect.bind
    has_team = "team_id" in existing_cols
    has_status = "status" in existing_cols
    has_updated_at = "updated_at" in existing_cols
    unsettled_statuses = frozenset({HANDBACK_STATUS_RECEIVED, *PENDING_CLOSE_TO_CLOSED})
    where = ""
    params: tuple[Any, ...] = ()
    if has_team:
        where = f" WHERE (team_id = {p} OR team_id IS NULL)"
        params = (ctx.team_id,)
    select_cols = "handback_id, status, payload_json" if has_status else "handback_id, NULL, payload_json"
    rows = conn.execute(
        f"SELECT {select_cols} FROM worker_task_handbacks{where}",
        params,
    ).fetchall()

    def _quarantine_invalid_settled(hb_id: Any, status_val: Any) -> None:
        if not has_status or str(status_val) == HANDBACK_STATUS_INVALID_SETTLED:
            return
        if has_updated_at:
            set_clause = f"status = {p}, updated_at = {p}"
            upd_params: list[Any] = [HANDBACK_STATUS_INVALID_SETTLED, ctx.now.isoformat(), hb_id]
        else:
            set_clause = f"status = {p}"
            upd_params = [HANDBACK_STATUS_INVALID_SETTLED, hb_id]
        if has_team:
            conn.execute(
                f"UPDATE worker_task_handbacks SET {set_clause} "
                f"WHERE handback_id = {p} AND (team_id = {p} OR team_id IS NULL)",
                (*upd_params, ctx.team_id),
            )
        else:
            conn.execute(
                f"UPDATE worker_task_handbacks SET {set_clause} WHERE handback_id = {p}",
                tuple(upd_params),
            )

    def _record_or_raise_invalid(hb_id: Any, status_val: Any, exc: Exception) -> None:
        detail = str(exc).splitlines()[0][:200]
        is_settled = status_val is not None and str(status_val) not in unsettled_statuses
        if not is_settled:
            raise RuntimeError(
                f"Unsettled handback row {hb_id} in worker_task_handbacks could not be upgraded "
                f"(status={status_val}): {detail}"
            ) from exc
        if str(status_val) == HANDBACK_STATUS_INVALID_SETTLED:
            return
        _quarantine_invalid_settled(hb_id, status_val)
        ctx.issues.append(
            GatewayWorkUpgradeIssue(
                category="invalid_settled_handback",
                table="worker_task_handbacks",
                record_id=str(hb_id),
                reason=(
                    "A historical settled handback record did not match the current record format "
                    f"and was quarantined as {HANDBACK_STATUS_INVALID_SETTLED} (previous status={status_val})."
                ),
                detail=detail,
            )
        )
        LOGGER.warning(
            "Quarantined an invalid historical settled handback row during upgrade. "
            "event=gateway_work_upgrade_invalid_settled_handback handback_id=%s status=%s error=%s",
            hb_id,
            status_val,
            detail,
        )

    for row in rows:
        handback_id, row_status, raw = _row_values(row)
        if not isinstance(raw, str) or not raw.strip():
            continue
        try:
            doc = json.loads(raw)
        except Exception as exc:  # noqa: BLE001 - C23: tolerate corrupt settled historical rows
            _record_or_raise_invalid(handback_id, row_status, exc)
            continue
        if not isinstance(doc, dict):
            _record_or_raise_invalid(
                handback_id, row_status, ValueError(f"expected JSON object, got {type(doc).__name__}")
            )
            continue
        changed = False
        had_legacy_class = False
        if _raw_may_contain_legacy_data(raw):
            doc, tree_changed = _convert_json_tree(
                doc,
                ctx=ctx,
                table="worker_task_handbacks.payload_json",
                record_id=str(handback_id),
                convert_chat_fields=True,
            )
            changed = changed or tree_changed
        if doc.get("message_class") == "WorkerTaskHandbackV1":
            doc = {k: v for k, v in doc.items() if k != "message_class"}
            changed = True
            had_legacy_class = True
        if changed:
            if had_legacy_class or "handed_back" in doc:
                try:
                    # Validate converted durable record (allows settled >32-char worker_agent_id, Decision 105).
                    validated = WorkerHandbackRecord.model_validate(doc)
                    serialized = validated.model_dump_json()
                except Exception as exc:  # noqa: BLE001 - C23: tolerate invalid settled historical rows
                    _record_or_raise_invalid(handback_id, row_status, exc)
                    continue
            else:
                serialized = canonical_json(doc)
            if has_team:
                conn.execute(
                    f"UPDATE worker_task_handbacks SET payload_json = {p} "
                    f"WHERE handback_id = {p} AND (team_id = {p} OR team_id IS NULL)",
                    (serialized, handback_id, ctx.team_id),
                )
            else:
                conn.execute(
                    f"UPDATE worker_task_handbacks SET payload_json = {p} WHERE handback_id = {p}",
                    (serialized, handback_id),
                )
            if had_legacy_class:
                ctx.counts.worker_handbacks_converted += 1
        elif has_status and str(row_status) != HANDBACK_STATUS_INVALID_SETTLED:
            try:
                WorkerHandbackRecord.model_validate(doc)
            except Exception as exc:  # noqa: BLE001 - F6/DI-4: quarantine unreadable historical settled rows
                _record_or_raise_invalid(handback_id, row_status, exc)
                continue


def _retire_legacy_runtime_custody_table(conn: Any, dialect: SqlDialect) -> None:
    """Idempotently migrate remaining ``runtime_task_custody`` rows into ``team_services_task_custody`` and drop the old table (A4)."""

    if not _table_exists(conn, dialect, "runtime_task_custody"):
        return
    from storage.team_custody_repository import ensure_team_custody_schema

    # ensure_team_custody_schema creates team_services_task_custody if absent, copies remaining
    # rows idempotently (ON CONFLICT DO NOTHING), and drops runtime_task_custody + its index.
    ensure_team_custody_schema(conn, dialect)


def _row_may_contain_obsolete_deferred(raw_messages: Any, obsolete_classes: frozenset[str]) -> bool:
    if not raw_messages:
        return False
    if any(f'"{cls}"' in raw_messages for cls in obsolete_classes):
        return True
    return "ScheduledMessage" in obsolete_classes and '"schedule_id"' in raw_messages


def _filter_obsolete_deferred_row(
    *,
    owner_agent_id: Any,
    parsed: list[Any],
    obsolete_classes: frozenset[str],
    stage_label: str,
    counts: GatewayWorkUpgradeCounts,
) -> tuple[list[Any], list[GatewayWorkUpgradeIssue]]:
    kept: list[Any] = []
    row_issues: list[GatewayWorkUpgradeIssue] = []
    for idx, item in enumerate(parsed):
        obsolete_cls = _deferred_item_obsolete_class(item)
        if obsolete_cls not in obsolete_classes:
            kept.append(item)
            continue
        msg_id = str((item.get("msg_header") or {}).get("message_id") or f"idx:{idx}")
        counts.deferred_messages_removed += 1
        row_issues.append(
            GatewayWorkUpgradeIssue(
                category="deferred_message_removed",
                table="agent_deferred_messages",
                record_id=f"{owner_agent_id}:{msg_id}",
                reason=f"obsolete_wrapper_{obsolete_cls}",
                detail=f"Removed retired {obsolete_cls} deferred wrapper entry.",
            )
        )
        LOGGER.warning(
            "Removed retired %s deferred message during %s upgrade. "
            "event=gateway_work_upgrade_deferred_removed owner_agent_id=%s message_id=%s class=%s",
            obsolete_cls,
            stage_label,
            owner_agent_id,
            msg_id,
            obsolete_cls,
        )
    return kept, row_issues


def _remove_obsolete_deferred_messages(
    manager_storage: StorageSettings | None,
    *,
    team_id: str,
    counts: GatewayWorkUpgradeCounts,
    persist_issues: Callable[[Sequence[GatewayWorkUpgradeIssue]], None],
    obsolete_classes: frozenset[str],
    stage_label: str,
) -> list[GatewayWorkUpgradeIssue]:
    """Prune retired wrapper entries named in ``obsolete_classes`` from ``agent_deferred_messages``."""

    if manager_storage is None or not obsolete_classes:
        return []
    connect = _open_connection_if_exists(manager_storage)
    if connect is None:
        return []
    dialect = _dialect_for(manager_storage)
    p = dialect.bind
    issues: list[GatewayWorkUpgradeIssue] = []
    with connect() as conn:
        if not _table_exists(conn, dialect, "agent_deferred_messages"):
            return []
        if dialect == SQLITE:
            conn.execute("BEGIN IMMEDIATE")
        try:
            lock_clause = " ORDER BY owner_agent_id FOR UPDATE" if dialect == POSTGRES else ""
            rows = conn.execute(
                f"SELECT owner_agent_id, messages_json FROM agent_deferred_messages "
                f"WHERE (team_id = {p} OR team_id IS NULL){lock_clause}",
                (team_id,),
            ).fetchall()
            for row in rows:
                owner_agent_id, raw_messages = _row_values(row)
                if not _row_may_contain_obsolete_deferred(raw_messages, obsolete_classes):
                    continue
                parsed = json.loads(raw_messages)
                if not isinstance(parsed, list):
                    continue
                kept, row_issues = _filter_obsolete_deferred_row(
                    owner_agent_id=owner_agent_id,
                    parsed=parsed,
                    obsolete_classes=obsolete_classes,
                    stage_label=stage_label,
                    counts=counts,
                )
                if row_issues:
                    issues.extend(row_issues)
                    conn.execute(
                        f"UPDATE agent_deferred_messages SET messages_json = {p} WHERE owner_agent_id = {p}",
                        (canonical_json(kept), owner_agent_id),
                    )
            if issues:
                persist_issues(issues)
            conn.commit()
        except BaseException:
            conn.rollback()
            raise
    return issues


def _run_stage4_manager_upgrade(
    manager_storage: StorageSettings | None,
    *,
    layout: Any,
    team_id: str,
    now: datetime,
    counts: GatewayWorkUpgradeCounts,
    persist_issues: Callable[[Sequence[GatewayWorkUpgradeIssue]], None],
) -> list[GatewayWorkUpgradeIssue]:
    """For stage-1/2/3 -> stage-4 upgrades, convert legacy handbacks, prune deferred ``WorkerTaskHandbackV1``, and drop ``runtime_task_custody`` (C23, A4)."""

    if manager_storage is None:
        return []
    connect = _open_connection_if_exists(manager_storage)
    if connect is None:
        return []
    dialect = _dialect_for(manager_storage)
    p = dialect.bind
    ensure_delivery_ref_key(layout)
    delivery_refs = DeliveryRefs.load(layout, team_id)
    ctx = _UpgradeContext(
        team_id=team_id,
        now=now,
        delivery_refs=delivery_refs,
        counts=counts,
        issues=[],
    )
    with connect() as conn:
        if dialect == SQLITE:
            conn.execute("BEGIN IMMEDIATE")
        try:
            _convert_worker_task_handbacks(conn, dialect, ctx)
            if _table_exists(conn, dialect, "agent_deferred_messages"):
                lock_clause = " ORDER BY owner_agent_id FOR UPDATE" if dialect == POSTGRES else ""
                rows = conn.execute(
                    f"SELECT owner_agent_id, messages_json FROM agent_deferred_messages "
                    f"WHERE (team_id = {p} OR team_id IS NULL){lock_clause}",
                    (team_id,),
                ).fetchall()
                for row in rows:
                    owner_agent_id, raw_messages = _row_values(row)
                    if not raw_messages or '"WorkerTaskHandbackV1"' not in raw_messages:
                        continue
                    parsed = json.loads(raw_messages)
                    if not isinstance(parsed, list):
                        continue
                    kept: list[Any] = []
                    row_changed = False
                    for idx, item in enumerate(parsed):
                        if _deferred_item_obsolete_class(item) == "WorkerTaskHandbackV1":
                            msg_id = str((item.get("msg_header") or {}).get("message_id") or f"idx:{idx}")
                            counts.deferred_messages_removed += 1
                            ctx.issues.append(
                                GatewayWorkUpgradeIssue(
                                    category="deferred_message_removed",
                                    table="agent_deferred_messages",
                                    record_id=f"{owner_agent_id}:{msg_id}",
                                    reason="obsolete_wrapper_WorkerTaskHandbackV1",
                                    detail="Removed retired WorkerTaskHandbackV1 deferred wrapper entry.",
                                )
                            )
                            row_changed = True
                            continue
                        kept.append(item)
                    if row_changed:
                        conn.execute(
                            f"UPDATE agent_deferred_messages SET messages_json = {p} WHERE owner_agent_id = {p}",
                            (canonical_json(kept), owner_agent_id),
                        )
            _retire_legacy_runtime_custody_table(conn, dialect)
            if ctx.issues:
                persist_issues(ctx.issues)
            conn.commit()
        except BaseException:
            conn.rollback()
            raise
    return ctx.issues


def _convert_manager_database(conn: Any, dialect: SqlDialect, ctx: _UpgradeContext) -> None:
    """Convert all agent-side tables on the manager connection inside one uncommitted transaction."""

    # Run schema prerequisite (ALTER TABLE on SQLite) BEFORE any DML UPDATEs so a rollback
    # (for example if a separate gateway DB fails to commit) preserves every original row.
    if _table_exists(conn, dialect, "scheduled_messages"):
        begin_schema_setup(conn, "storage.schedule_repository")
        ensure_column(conn, "scheduled_messages", "delivery_ref", "TEXT", logger=LOGGER)
    _retire_legacy_runtime_custody_table(conn, dialect)
    _convert_active_task_runtime(conn, dialect, ctx)
    _convert_retired_task_runtime(conn, dialect, ctx)
    _convert_agent_deferred_messages(conn, dialect, ctx)
    _convert_worker_task_handbacks(conn, dialect, ctx)
    _convert_scheduled_messages(conn, dialect, ctx)
    _convert_simple_json_columns(
        conn,
        dialect,
        ctx,
        table="scheduled_run_problems",
        pk_column="schedule_id",
        json_columns=("failed_json", "recovered_json"),
        team_column="team_id",
    )
    _convert_simple_json_columns(
        conn,
        dialect,
        ctx,
        table="schedule_worker_bindings",
        pk_column="schedule_id",
        json_columns=("payload_json", "previous_binding_json", "pending_schedule_json"),
        team_column="team_id",
    )
    _convert_simple_json_columns(
        conn,
        dialect,
        ctx,
        table="completed_tasks",
        pk_column="archive_id",
        json_columns=("task_data",),
        team_column="team_id",
    )
    _convert_conversation_task_links(conn, dialect, ctx)
    _convert_person_held_rows(conn, dialect, ctx)
    _convert_pinned_memory(conn, dialect, ctx)


def _convert_gateway_database(conn: Any, dialect: SqlDialect, ctx: _UpgradeContext) -> None:
    """Convert legacy attachment refs in gateway tables and backfill ``gateway_scheduled_targets``."""

    if ctx.scheduled_targets:
        _ensure_gateway_scheduled_targets_table(conn, dialect)
    _convert_simple_json_columns(
        conn,
        dialect,
        ctx,
        table="gateway_held_guidance",
        pk_column="correlation_id",
        json_columns=("steering_json",),
        convert_chat_fields=False,
    )
    _convert_simple_json_columns(
        conn,
        dialect,
        ctx,
        table="gateway_deliveries",
        pk_column="delivery_id",
        json_columns=("payload_json",),
        convert_chat_fields=False,
    )
    _convert_simple_json_columns(
        conn,
        dialect,
        ctx,
        table="gateway_questions",
        pk_column="task_query_id",
        json_columns=("query_payload_json",),
        convert_chat_fields=False,
    )
    _backfill_gateway_scheduled_targets(conn, dialect, ctx)


def _convert_databases(
    *,
    manager_storage: StorageSettings | None,
    gateway_storage: StorageSettings | None,
    ctx: _UpgradeContext,
    persist_issues: Callable[[Sequence[GatewayWorkUpgradeIssue]], None],
) -> None:
    """Run manager and gateway conversions with safe separate-DB commit ordering (C66).

    When the manager and gateway use distinct databases, ``gateway_scheduled_targets`` is
    created/opened and committed BEFORE the manager database commits the ``session_key``
    removal from ``scheduled_messages``. If writing or committing the gateway database fails,
    the manager transaction rolls back so ``session_key`` remains intact for retry.
    """

    manager_connect = _open_connection_if_exists(manager_storage) if manager_storage is not None else None
    distinct_gateway = gateway_storage is not None and not _same_storage(manager_storage, gateway_storage)

    if not distinct_gateway:
        if manager_connect is None or manager_storage is None:
            return
        mgr_dialect = _dialect_for(manager_storage)
        with manager_connect() as conn:
            # Ensure target table exists before any DML UPDATEs so SQLite DDL never splits the transaction.
            if (
                _table_exists(conn, mgr_dialect, "scheduled_messages")
                and conn.execute("SELECT 1 FROM scheduled_messages LIMIT 1").fetchone() is not None
            ):
                _ensure_gateway_scheduled_targets_table(conn, mgr_dialect)
            _convert_manager_database(conn, mgr_dialect, ctx)
            _convert_gateway_database(conn, mgr_dialect, ctx)
            persist_issues(ctx.issues)
            conn.commit()
        return

    assert gateway_storage is not None
    gw_dialect = _dialect_for(gateway_storage)
    if manager_connect is not None and manager_storage is not None:
        mgr_dialect = _dialect_for(manager_storage)
        with manager_connect() as mgr_conn:
            _convert_manager_database(mgr_conn, mgr_dialect, ctx)
            # Open (or create, when scheduled_targets need backfilling) and commit the gateway DB
            # BEFORE committing manager_conn so session_key is never stripped before targets are durable.
            gw_connect = _open_connection(
                gateway_storage, create_if_missing=bool(ctx.scheduled_targets)
            )
            if gw_connect is not None:
                with gw_connect() as gw_conn:
                    _convert_gateway_database(gw_conn, gw_dialect, ctx)
                    persist_issues(ctx.issues)
                    gw_conn.commit()
            persist_issues(ctx.issues)
            mgr_conn.commit()
        return

    gw_connect = _open_connection_if_exists(gateway_storage)
    if gw_connect is not None:
        with gw_connect() as gw_conn:
            _convert_gateway_database(gw_conn, gw_dialect, ctx)
            persist_issues(ctx.issues)
            gw_conn.commit()


_INCREMENTAL_DEFERRED_STAGE_PRUNING: Final[tuple[tuple[int, frozenset[str], str], ...]] = (
    (5, _STAGE5_OBSOLETE_DEFERRED_CLASSES, "stage-5"),
    (6, _STAGE6_OBSOLETE_DEFERRED_CLASSES, "stage-6"),
    (7, _STAGE7_OBSOLETE_DEFERRED_CLASSES, "stage-7"),
)


def _pending_already_copied_seqs(
    pending_issues: Sequence[GatewayWorkUpgradeIssue],
    *,
    work_stream: str,
) -> frozenset[int]:
    copied: set[int] = set()
    for issue in pending_issues:
        if (
            issue.category == "queued_message_set_aside"
            and issue.table == work_stream
            and issue.record_id.startswith("seq:")
        ):
            raw_seq = issue.record_id[4:]
            if raw_seq.isdigit():
                copied.add(int(raw_seq))
    return frozenset(copied)


def _run_database_upgrades(
    config: "GatewayInstanceConfig",
    *,
    prior_stage: int,
    team_id: str,
    moment: datetime,
    source_env: Mapping[str, str],
    manager_storage: StorageSettings | None,
    gateway_storage: StorageSettings | None,
    counts: GatewayWorkUpgradeCounts,
    nats_issues: list[GatewayWorkUpgradeIssue],
    persist_issues: Callable[[Sequence[GatewayWorkUpgradeIssue]], None],
) -> list[GatewayWorkUpgradeIssue]:
    """Run full (Stage 0 -> 7) or incremental (Stage 1..6 -> 7) database upgrades."""

    if prior_stage < 1:
        has_any_db = any(
            _open_connection_if_exists(st) is not None
            for _role, st in _distinct_storages(config, env=source_env)
        )
        if not has_any_db:
            if nats_issues:
                persist_issues(nats_issues)
            return list(nats_issues)
        ensure_delivery_ref_key(config.layout)
        delivery_refs = DeliveryRefs.load(config.layout, team_id)
        ctx = _UpgradeContext(
            team_id=team_id,
            now=moment,
            delivery_refs=delivery_refs,
            counts=counts,
            issues=list(nats_issues),
        )
        _convert_databases(
            manager_storage=manager_storage,
            gateway_storage=gateway_storage,
            ctx=ctx,
            persist_issues=persist_issues,
        )
        return ctx.issues

    incremental: list[GatewayWorkUpgradeIssue] = []
    if prior_stage < 2:
        incremental.extend(
            _remove_stage2_obsolete_deferred_messages(
                manager_storage, team_id=team_id, counts=counts, persist_issues=persist_issues
            )
        )
    if prior_stage < 4:
        incremental.extend(
            _run_stage4_manager_upgrade(
                manager_storage,
                layout=config.layout,
                team_id=team_id,
                now=moment,
                counts=counts,
                persist_issues=persist_issues,
            )
        )
    for target_stage, classes, label in _INCREMENTAL_DEFERRED_STAGE_PRUNING:
        if prior_stage < target_stage:
            incremental.extend(
                _remove_obsolete_deferred_messages(
                    manager_storage,
                    team_id=team_id,
                    counts=counts,
                    persist_issues=persist_issues,
                    obsolete_classes=classes,
                    stage_label=label,
                )
            )
    if nats_issues and not incremental:
        persist_issues(nats_issues)
    return [*nats_issues, *incremental]


def upgrade_gateway_work(
    config: "GatewayInstanceConfig",
    *,
    env: Mapping[str, str] | None = None,
    check_nats: bool = True,
    mark_nats_clean: bool = False,
    drain_work_stream: Callable[
        ["GatewayInstanceConfig", datetime],
        tuple[int, int, int, list[GatewayWorkUpgradeIssue]],
    ]
    | None = None,
    now: datetime | None = None,
) -> GatewayWorkUpgradeResult:
    """Run the one-time Stage-7 upgrade for agent-side chat fields, attachments, old queued work, and legacy streams.

    Idempotent: once ``InstanceLayout.gateway_work_upgrade_path`` records ``stage >= 7`` with
    ``nats_checked=True`` for the current team and no pending report remains, a second start
    returns ``already_done=True`` without touching any store, trust file, or NATS stream.
    Running with ``check_nats=False`` (for example ``--skip-nats``) upgrades local databases
    while recording ``nats_checked=False`` so the next normal online start still drains
    ``<prefix>_WORK`` and deletes both legacy streams.
    """

    team_id = str(config.manager.team_id)
    marker_path = config.layout.gateway_work_upgrade_path
    pending_path = config.layout.gateway_work_pending_report_path
    moment = _utc(now) if now is not None else datetime.now(timezone.utc)
    source_env = os.environ if env is None else env

    pending_issues = _load_pending_report(pending_path, team_id)
    prior_stage, prior_nats_checked = _marker_state_for_team(marker_path, team_id)
    need_db_upgrade = prior_stage < CURRENT_UPGRADE_STAGE
    need_nats_upgrade = (drain_work_stream is not None or check_nats) and not prior_nats_checked
    need_mark_clean = mark_nats_clean and not prior_nats_checked

    if not need_db_upgrade and not need_nats_upgrade and not need_mark_clean and not pending_issues:
        return GatewayWorkUpgradeResult(already_done=True)

    counts = GatewayWorkUpgradeCounts()
    persisted_issues: list[GatewayWorkUpgradeIssue] = list(pending_issues)

    def _persist_issues(new_issues: Sequence[GatewayWorkUpgradeIssue]) -> None:
        nonlocal persisted_issues
        merged = _merge_issues(persisted_issues, new_issues)
        if merged:
            _write_pending_report(pending_path, team_id=team_id, issues=merged, now=moment)
            persisted_issues = merged

    def _persist_one_issue(issue: GatewayWorkUpgradeIssue) -> None:
        _persist_issues([issue])

    manager_storage, gateway_storage = _resolve_storages(config, env=source_env)

    # If DBs and NATS are already done and only a pending administrator report remained, deliver it and finish.
    if not need_db_upgrade and not need_nats_upgrade and not need_mark_clean:
        notice_stored = _report_issues(manager_storage, team_id=team_id, issues=persisted_issues, now=moment)
        if notice_stored:
            _remove_pending_report(pending_path)
        return GatewayWorkUpgradeResult(
            already_done=False,
            had_legacy_data=bool(persisted_issues),
            counts=counts,
            issues=tuple(persisted_issues),
            notice_stored=notice_stored,
        )

    # 1. Backfill missing gateway edges in trust/expected-hosts.json if present (stage 1 only).
    if prior_stage < 1:
        counts.expected_hosts_backfilled = len(backfill_expected_host_edges(config.layout, team_id=team_id))

    # 2. Drain remaining messages from <prefix>_WORK FIRST (after checking UA1_DLQ room) and delete
    #    both <prefix>_WORK and <prefix>_DEAD_LETTER. If UA1_DLQ lacks room, this raises
    #    DeadLetterRoomInsufficientError before changing DBs, deleting streams, or writing the marker.
    nats_issues: list[GatewayWorkUpgradeIssue] = []
    if need_nats_upgrade:
        work_stream = legacy_work_stream_name(team_id, config.transport.subject_prefix)
        already_copied = _pending_already_copied_seqs(pending_issues, work_stream=work_stream)
        if drain_work_stream is not None:
            set_aside, deleted_consumers, deleted_streams, nats_issues = drain_work_stream(config, moment)
            if nats_issues:
                _persist_issues(nats_issues)
        else:
            set_aside, deleted_consumers, deleted_streams, nats_issues = asyncio.run(
                _drain_legacy_work_stream_live(
                    config,
                    now=moment,
                    on_issue_set_aside=_persist_one_issue,
                    already_copied_seqs=already_copied,
                )
            )
        counts.queued_messages_set_aside = set_aside
        counts.obsolete_consumers_deleted = deleted_consumers
        counts.legacy_streams_deleted = deleted_streams

    # 3. Database conversion (Stage 0 -> 7 full conversion, or Stage 1..6 -> 7 incremental steps).
    new_issues = (
        _run_database_upgrades(
            config,
            prior_stage=prior_stage,
            team_id=team_id,
            moment=moment,
            source_env=source_env,
            manager_storage=manager_storage,
            gateway_storage=gateway_storage,
            counts=counts,
            nats_issues=nats_issues,
            persist_issues=_persist_issues,
        )
        if need_db_upgrade
        else list(nats_issues)
    )

    all_issues = _merge_issues(persisted_issues, new_issues)
    notice_stored = _report_issues(manager_storage, team_id=team_id, issues=all_issues, now=moment)
    if not all_issues or notice_stored:
        _remove_pending_report(pending_path)
    final_nats_checked = prior_nats_checked or need_nats_upgrade or mark_nats_clean
    _write_marker(
        marker_path,
        team_id=team_id,
        counts=counts,
        now=moment,
        nats_checked=final_nats_checked,
    )

    had_legacy = any(v > 0 for v in counts.as_dict().values()) or bool(all_issues)
    LOGGER.info(
        "Protocol 1 gateway-work upgrade completed (stage=%d). event=gateway_work_upgraded "
        "team_id=%s prior_stage=%d nats_checked=%s had_legacy=%s chat_converted=%d chat_unconvertible=%d pinned_cleared=%d "
        "scheduled_targets=%d attachments_converted=%d attachments_unconvertible=%d "
        "deferred_removed=%d queued_set_aside=%d consumers_deleted=%d streams_deleted=%d edges_backfilled=%d",
        CURRENT_UPGRADE_STAGE,
        team_id,
        prior_stage,
        str(final_nats_checked).lower(),
        str(had_legacy).lower(),
        counts.chat_contexts_converted,
        counts.chat_contexts_unconvertible,
        counts.pinned_memory_rows_cleared,
        counts.scheduled_targets_backfilled,
        counts.attachments_converted,
        counts.attachments_unconvertible,
        counts.deferred_messages_removed,
        counts.queued_messages_set_aside,
        counts.obsolete_consumers_deleted,
        counts.legacy_streams_deleted,
        counts.expected_hosts_backfilled,
    )
    return GatewayWorkUpgradeResult(
        already_done=False,
        had_legacy_data=had_legacy,
        counts=counts,
        issues=tuple(all_issues),
        notice_stored=notice_stored,
    )


__all__ = [
    "CURRENT_UPGRADE_STAGE",
    "DeadLetterRoomInsufficientError",
    "GatewayWorkUpgradeCounts",
    "GatewayWorkUpgradeIssue",
    "GatewayWorkUpgradeResult",
    "LEGACY_CHAT_FIELDS",
    "PINNED_MEMORY_CHAT_COLUMNS",
    "backfill_expected_host_edges",
    "classify_legacy_work_message",
    "drain_legacy_work_stream_with_host",
    "gateway_work_upgrade_done",
    "has_existing_instance_state",
    "has_pending_gateway_work_report",
    "legacy_dead_letter_stream_name",
    "legacy_work_stream_name",
    "upgrade_gateway_work",
]
