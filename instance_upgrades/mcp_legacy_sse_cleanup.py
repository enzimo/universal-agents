"""Upgrade helper retiring saved MCP connection records that still use legacy SSE.

Legacy MCP SSE (``sse`` / ``legacy_sse``) was removed when upgrading to MCP SDK 2.3.
``instance_config.yaml`` schema migration 17 -> 18 automatically drops the retired
``mcp.legacy_sse`` settings block, but any previously saved connection record in
``runtime/mcp-connections/records/mcp_conn_*.json`` with ``descriptor.transport``
set to ``legacy_sse`` or ``sse`` would cause ``MCPConnectionStore.list_records()``
to fail validation at startup.

Before services start, this helper detects such saved records, archives them (and
any matching operation-level metadata file) under
``runtime/mcp-connections/retired-legacy-sse/`` so startup can proceed, logs a
clear warning for each archived record, and creates a durable administrator Access
Inbox notice (``AccessNoticeKind.MCP_LEGACY_SSE_RETIRED``) explaining what moved
and what to update next.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime
import hashlib
import json
import logging
import os
from pathlib import Path
import secrets
import sqlite3
from typing import Any, Mapping, Sequence

from custom_messages.contracts.access_v2 import (
    AccessNoticeKind,
    AccessNoticeV1,
)
from custom_messages.contracts.common_v1 import utc_now
from id_generation import new_id_suffix
from mcp_control.registry import (
    MCPConnectionPaths,
    registry_lock,
    resolve_mcp_connection_paths,
)
from storage.access_repository import AccessRepository
from ua_kernel.person_roles import PERSON_ROLE_ADMIN


LOGGER = logging.getLogger(__name__)
RETIRED_LEGACY_SSE_TRANSPORTS = frozenset({"sse", "legacy_sse"})
RETIRED_LEGACY_SSE_DIRNAME = "retired-legacy-sse"
PENDING_NOTICE_FILENAME = "pending-notice.json"


@dataclass(frozen=True)
class RetiredLegacySseMcpRecord:
    """Summary of one archived legacy-SSE MCP connection record."""

    connection_id: str
    connection_name: str
    source: str
    transport: str
    lifecycle: str
    endpoint: str | None
    server_url_env: str | None
    archived_path: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "RetiredLegacySseMcpRecord":
        return cls(
            connection_id=str(payload.get("connection_id") or "").strip(),
            connection_name=str(payload.get("connection_name") or "").strip(),
            source=str(payload.get("source") or "").strip(),
            transport=str(payload.get("transport") or "").strip(),
            lifecycle=str(payload.get("lifecycle") or "").strip(),
            endpoint=(str(payload["endpoint"]).strip() if payload.get("endpoint") else None),
            server_url_env=(
                str(payload["server_url_env"]).strip()
                if payload.get("server_url_env")
                else None
            ),
            archived_path=str(payload.get("archived_path") or "").strip(),
        )


def _retired_transport_name(payload: Any) -> str | None:
    if not isinstance(payload, Mapping):
        return None
    descriptor = payload.get("descriptor")
    if not isinstance(descriptor, Mapping):
        return None
    normalized = str(descriptor.get("transport") or "").strip().lower().replace("-", "_")
    if normalized in RETIRED_LEGACY_SSE_TRANSPORTS:
        return normalized
    return None


def _unique_archive_target(archive_dir: Path, filename: str) -> Path:
    candidate = archive_dir / filename
    if not candidate.exists():
        return candidate
    stem, suffix = Path(filename).stem, Path(filename).suffix
    return archive_dir / f"{stem}.{new_id_suffix()}{suffix}"


def _archive_record_file(
    record_path: Path,
    *,
    paths: MCPConnectionPaths,
    archive_dir: Path,
    payload: Mapping[str, Any],
    transport: str,
) -> RetiredLegacySseMcpRecord:
    archive_dir.mkdir(parents=True, mode=0o700, exist_ok=True)
    target = _unique_archive_target(archive_dir, record_path.name)
    os.replace(record_path, target)

    levels_source = paths.root / "levels" / record_path.name
    if not levels_source.is_symlink() and levels_source.is_file():
        levels_archive_dir = archive_dir / "levels"
        levels_archive_dir.mkdir(parents=True, mode=0o700, exist_ok=True)
        os.replace(levels_source, _unique_archive_target(levels_archive_dir, record_path.name))

    descriptor = payload.get("descriptor") if isinstance(payload.get("descriptor"), Mapping) else {}
    connection_id = str(payload.get("connection_id") or record_path.stem).strip()
    connection_name = str(descriptor.get("connection_name") or connection_id).strip()
    source = str(descriptor.get("source") or "unknown").strip()
    lifecycle = str(payload.get("lifecycle") or "unknown").strip()
    endpoint = str(descriptor.get("endpoint") or "").strip() or None
    server_url_env = str(descriptor.get("server_url_env") or "").strip() or None
    return RetiredLegacySseMcpRecord(
        connection_id=connection_id,
        connection_name=connection_name,
        source=source,
        transport=transport,
        lifecycle=lifecycle,
        endpoint=endpoint,
        server_url_env=server_url_env,
        archived_path=str(target),
    )


def _load_pending_records(
    pending_path: Path, *, logger: logging.Logger
) -> list[RetiredLegacySseMcpRecord]:
    if not pending_path.is_file():
        return []
    try:
        raw = json.loads(pending_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        logger.warning(
            "Could not read pending retired legacy-SSE MCP notice report at %s (%s). "
            "event=upgrade_retired_legacy_sse_mcp_pending_read_failed path=%s error=%s",
            pending_path,
            exc,
            pending_path,
            exc,
        )
        return []
    entries = raw.get("records") if isinstance(raw, Mapping) else None
    if not isinstance(entries, list):
        return []
    parsed: list[RetiredLegacySseMcpRecord] = []
    for item in entries:
        if isinstance(item, Mapping) and str(item.get("connection_id") or "").strip():
            parsed.append(RetiredLegacySseMcpRecord.from_dict(item))
    return parsed


def _save_pending_records(
    pending_path: Path, records: Sequence[RetiredLegacySseMcpRecord]
) -> None:
    pending_path.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
    os.chmod(pending_path.parent, 0o700)
    body = {
        "schema_version": 1,
        "records": [record.to_dict() for record in records],
    }
    payload = (json.dumps(body, indent=2, sort_keys=True) + "\n").encode("utf-8")
    tmp_path = pending_path.with_name(
        f".{pending_path.name}.tmp.{os.getpid()}.{secrets.token_hex(6)}"
    )
    fd = os.open(
        tmp_path,
        os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC,
        0o600,
    )
    try:
        try:
            os.fchmod(fd, 0o600)
            view = memoryview(payload)
            written = 0
            while written < len(view):
                written += os.write(fd, view[written:])
            os.fsync(fd)
        finally:
            os.close(fd)
        os.replace(tmp_path, pending_path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def _merge_records(
    existing: Sequence[RetiredLegacySseMcpRecord],
    added: Sequence[RetiredLegacySseMcpRecord],
) -> tuple[RetiredLegacySseMcpRecord, ...]:
    by_id: dict[str, RetiredLegacySseMcpRecord] = {}
    for record in (*existing, *added):
        by_id[record.connection_id] = record
    return tuple(sorted(by_id.values(), key=lambda item: (item.connection_name, item.connection_id)))


def _build_admin_notice(
    team_id: str,
    records: Sequence[RetiredLegacySseMcpRecord],
    *,
    now: datetime,
) -> AccessNoticeV1:
    count = len(records)
    names = ", ".join(sorted({record.connection_name for record in records}))
    title = (
        f"Retired legacy SSE MCP connection archived: {names}"
        if count == 1
        else f"Retired legacy SSE MCP connections archived ({count})"
    )
    lines = [
        "Legacy MCP SSE transport was retired in this release. To prevent startup failure, "
        f"{count} saved MCP connection record(s) using legacy SSE were moved out of "
        "runtime/mcp-connections/records/ into runtime/mcp-connections/retired-legacy-sse/:",
        "",
    ]
    for record in records[:20]:
        target_hint = record.endpoint or (
            f"env:{record.server_url_env}" if record.server_url_env else "configured endpoint"
        )
        lines.append(
            f"- {record.connection_name} ({record.connection_id}, source={record.source}, "
            f"was {record.lifecycle}, {target_hint}) -> {record.archived_path}"
        )
    if count > 20:
        lines.append(f"- ... and {count - 20} more (see startup logs).")
    lines.extend(
        [
            "",
            "Next steps:",
            "1. For configured servers in instance_config.yaml, switch transport to "
            "'websocket', 'streamable_http', or 'stdio' and update the endpoint URL "
            "(for Crawl4AI, use transport: 'websocket' with ws://.../mcp/ws or wss://.../mcp/ws).",
            "2. For agent-proposed servers, re-propose the server using a supported transport.",
            "3. Approve the replacement connection in Gateway MCP controls and confirm its linked account.",
        ]
    )
    fingerprint = hashlib.sha256(
        json.dumps(
            [(r.connection_id, r.connection_name, r.archived_path) for r in records],
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()[:24]
    return AccessNoticeV1(
        notice_id=f"mcp_legacy_sse_retired:{team_id}:{fingerprint}"[:120],
        team_id=team_id,
        kind=AccessNoticeKind.MCP_LEGACY_SSE_RETIRED,
        recipient_roles=(PERSON_ROLE_ADMIN,),
        title=title[:400],
        summary="\n".join(lines)[:4000],
        created_at_utc=now,
    )


def _deliver_admin_notice(
    config: Any,
    records: Sequence[RetiredLegacySseMcpRecord],
    *,
    paths: MCPConnectionPaths,
    pending_path: Path,
    env: Mapping[str, str] | None,
    logger: logging.Logger,
    now: datetime,
) -> bool:
    team_id = str(getattr(getattr(config, "manager", None), "team_id", "") or "").strip()
    if not team_id:
        return False
    resolve_storage = getattr(config, "resolve_manager_storage_settings", None)
    if not callable(resolve_storage):
        return False
    try:
        storage = resolve_storage(env=env)
        notice = _build_admin_notice(team_id, records, now=now)
        AccessRepository(storage).create_notice_if_absent(notice)
    except (OSError, sqlite3.Error, RuntimeError, ValueError) as exc:
        logger.warning(
            "Archived %d legacy-SSE MCP connection record(s), but could not store the "
            "administrator Access Inbox notice (%s); keeping %s to retry on next start. "
            "event=upgrade_retired_legacy_sse_mcp_notice_failed team_id=%s count=%d error=%s",
            len(records),
            exc,
            pending_path,
            team_id,
            len(records),
            exc,
        )
        return False

    delivered_ids = {record.connection_id for record in records}
    try:
        with registry_lock(paths):
            current_pending = _load_pending_records(pending_path, logger=logger)
            remaining = [
                item for item in current_pending if item.connection_id not in delivered_ids
            ]
            if remaining:
                _save_pending_records(pending_path, remaining)
            else:
                pending_path.unlink(missing_ok=True)
    except OSError as exc:
        logger.warning(
            "Stored administrator notice for retired legacy-SSE MCP records, but could not "
            "remove %s (%s). event=upgrade_retired_legacy_sse_mcp_pending_cleanup_failed path=%s",
            pending_path,
            exc,
            pending_path,
        )
    logger.info(
        "Stored administrator Access Inbox notice for %d retired legacy-SSE MCP record(s). "
        "event=upgrade_retired_legacy_sse_mcp_notice_stored team_id=%s count=%d",
        len(records),
        team_id,
        len(records),
    )
    return True


def retire_legacy_sse_mcp_records_for_launch(
    config: Any,
    *,
    env: Mapping[str, str] | None = None,
    logger: logging.Logger | None = None,
    now: datetime | None = None,
) -> tuple[RetiredLegacySseMcpRecord, ...]:
    """Archive any saved legacy-SSE MCP connection records before services start and alert admins.

    Returns the newly archived records from this run (empty when none were found).
    Any previously undelivered administrator notice in ``retired-legacy-sse/pending-notice.json``
    is retried automatically on subsequent launches.
    """

    log = logger or LOGGER
    paths = resolve_mcp_connection_paths(config.instance_root_path)
    archive_dir = paths.root / RETIRED_LEGACY_SSE_DIRNAME
    pending_path = archive_dir / PENDING_NOTICE_FILENAME

    if not paths.records.is_dir() and not pending_path.is_file():
        return ()

    archived_now: list[RetiredLegacySseMcpRecord] = []
    pending_before: list[RetiredLegacySseMcpRecord] = []
    with registry_lock(paths):
        pending_before = _load_pending_records(pending_path, logger=log)
        if paths.records.is_dir():
            for record_path in sorted(paths.records.glob("mcp_conn_*.json")):
                if record_path.is_symlink():
                    log.warning(
                        "Skipping symlinked MCP connection record during legacy-SSE cleanup. "
                        "event=upgrade_retired_legacy_sse_mcp_symlink_skipped path=%s",
                        record_path,
                    )
                    continue
                try:
                    payload = json.loads(record_path.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    # Leave unreadable or corrupt files untouched so strict registry loading surfaces them.
                    continue
                transport = _retired_transport_name(payload)
                if transport is None:
                    continue
                retired = _archive_record_file(
                    record_path,
                    paths=paths,
                    archive_dir=archive_dir,
                    payload=payload,
                    transport=transport,
                )
                archived_now.append(retired)
                log.warning(
                    "Archived saved MCP connection record using retired transport '%s' to %s. "
                    "Switch this MCP server to 'websocket', 'streamable_http', or 'stdio' and "
                    "approve the replacement connection in Gateway MCP controls. "
                    "event=upgrade_retired_legacy_sse_mcp_record connection_id=%s "
                    "connection_name=%s source=%s transport=%s archived_path=%s",
                    transport,
                    retired.archived_path,
                    retired.connection_id,
                    retired.connection_name,
                    retired.source,
                    transport,
                    retired.archived_path,
                )

        to_notify = _merge_records(pending_before, archived_now)
        if to_notify:
            _save_pending_records(pending_path, to_notify)

    if to_notify:
        _deliver_admin_notice(
            config,
            to_notify,
            paths=paths,
            pending_path=pending_path,
            env=env,
            logger=log,
            now=now or utc_now(),
        )

    return tuple(archived_now)


__all__ = [
    "PENDING_NOTICE_FILENAME",
    "RETIRED_LEGACY_SSE_DIRNAME",
    "RETIRED_LEGACY_SSE_TRANSPORTS",
    "RetiredLegacySseMcpRecord",
    "retire_legacy_sse_mcp_records_for_launch",
]
