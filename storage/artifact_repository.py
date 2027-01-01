"""Backend-neutral reference-counted Artifact Repository (SQLite and PostgreSQL).

Tracks artifact metadata, storage paths, SHA-256 digests, retention classes,
live references across tasks, context epochs, objectives, plans, and memory,
recoverable deletion, departed-person holds, and a state-change-only audit log.

Single SQL writer: this module owns all writes to ``artifacts``,
``artifact_references``, and ``artifact_audit_log``. Other storage modules that
coordinate inside their own transactions call the exported ``*_in_tx`` helpers.

Lock ordering invariant: whenever a transaction touches both conversation
threads and artifacts (for example epoch commit, epoch deletion, person
departure, or history cleanup), acquire the conversation-thread lock BEFORE
acquiring ``ARTIFACT_REPOSITORY_WRITE_LOCK_KEY`` so concurrent operations
cannot deadlock on PostgreSQL.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import sqlite3
from collections.abc import Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterator, Optional, Protocol

from id_generation import new_id

from .config import StorageSettings
from .delegated_task_repository import OPEN_DELEGATED_STATUSES
from .postgres_connection import (
    ARTIFACT_REPOSITORY_WRITE_LOCK_KEY,
    ensure_storage_parent_dir,
)
from .read_only import repositories_are_read_only
from .repository_base import (
    PostgresRepositoryMixin,
    SqliteRepositoryMixin,
    create_backend_repository,
)
from .row_codecs import utc_now_iso
from .schema_setup import begin_schema_setup
from .sql_dialect import POSTGRES, SqlDialect, table_exists
from .table_columns import ensure_column

logger = logging.getLogger(__name__)

# -- Lifecycle constants ----------------------------------------------------------

RETENTION_TRANSIENT = "transient"
RETENTION_SESSION = "session"
RETENTION_TASK = "task"
RETENTION_OBJECTIVE = "objective"
RETENTION_DURABLE = "durable"
VALID_RETENTION_CLASSES: frozenset[str] = frozenset(
    {
        RETENTION_TRANSIENT,
        RETENTION_SESSION,
        RETENTION_TASK,
        RETENTION_OBJECTIVE,
        RETENTION_DURABLE,
    }
)

STATE_ACTIVE = "active"
STATE_SOFT_DELETED = "soft_deleted"
STATE_HELD = "held"
STATE_PURGED = "purged"
OFFLOADED_TOOL_RESULT_ARTIFACT_KIND = "tool_result"
OFFLOADED_WORKER_RESPONSE_ARTIFACT_KIND = "worker_response"
# Offloaded manifests written under an agent's own state/tool_results directory
# cannot be opened across agents (tool ownership requires manifest.agent_id == caller.id).
NON_TRANSFERABLE_OFFLOAD_ARTIFACT_KINDS: frozenset[str] = frozenset(
    {
        OFFLOADED_TOOL_RESULT_ARTIFACT_KIND,
        OFFLOADED_WORKER_RESPONSE_ARTIFACT_KIND,
    }
)
VALID_ARTIFACT_STATES: frozenset[str] = frozenset(
    {
        STATE_ACTIVE,
        STATE_SOFT_DELETED,
        STATE_HELD,
        STATE_PURGED,
    }
)
PROTECTED_ARTIFACT_STATES: tuple[str, ...] = (
    STATE_ACTIVE,
    STATE_SOFT_DELETED,
    STATE_HELD,
)

REF_KIND_TASK = "task"
REF_KIND_CONTEXT_EPOCH = "context_epoch"
REF_KIND_OBJECTIVE = "objective"
REF_KIND_PLAN = "plan"
REF_KIND_MEMORY = "memory"
VALID_REF_KINDS: frozenset[str] = frozenset(
    {
        REF_KIND_TASK,
        REF_KIND_CONTEXT_EPOCH,
        REF_KIND_OBJECTIVE,
        REF_KIND_PLAN,
        REF_KIND_MEMORY,
    }
)

ARTIFACT_AUDIT_RETENTION_DAYS = 180
DEFAULT_SOFT_DELETE_GRACE_DAYS = 7

_ARTIFACTS_TABLE = "artifacts"
_ARTIFACT_REFS_TABLE = "artifact_references"
_ARTIFACT_AUDIT_TABLE = "artifact_audit_log"

_REQUIRED_ARTIFACT_COLUMNS: tuple[tuple[str, str], ...] = (
    ("owner_canonical_user_id", "TEXT NOT NULL DEFAULT ''"),
    ("owner_agent_id", "TEXT NOT NULL DEFAULT ''"),
    ("source_task_id", "TEXT NOT NULL DEFAULT ''"),
    ("source_conversation_id", "TEXT NOT NULL DEFAULT ''"),
    ("source_tool_name", "TEXT NOT NULL DEFAULT ''"),
    ("source_tool_use_id", "TEXT NOT NULL DEFAULT ''"),
    ("artifact_kind", "TEXT NOT NULL DEFAULT 'tool_result'"),
    ("sha256", "TEXT NOT NULL DEFAULT ''"),
    ("media_type", "TEXT NOT NULL DEFAULT 'application/octet-stream'"),
    ("size_bytes", "BIGINT NOT NULL DEFAULT 0"),
    ("retention_class", "TEXT NOT NULL DEFAULT 'task'"),
    ("state", "TEXT NOT NULL DEFAULT 'active'"),
    ("pre_hold_state", "TEXT"),
    ("soft_deleted_at_utc", "TEXT"),
    ("held_at_utc", "TEXT"),
    ("purged_at_utc", "TEXT"),
    ("file_removed_at_utc", "TEXT"),
    ("metadata_json", "TEXT NOT NULL DEFAULT '{}'"),
)


# -- Exceptions -------------------------------------------------------------------


class ArtifactRepositoryError(RuntimeError):
    """Base error for artifact repository operations."""


class ArtifactInputError(ArtifactRepositoryError):
    """Raised when an invalid retention class, reference kind, or path is passed."""


class ArtifactNotFoundError(ArtifactRepositoryError):
    """Raised when an artifact record does not exist or is not visible."""


class ArtifactAccessDeniedError(ArtifactRepositoryError):
    """Raised when a caller is not authorized to access or mutate an owned artifact."""


class ArtifactReferencedError(ArtifactRepositoryError):
    """Raised when deleting an artifact that still holds active references."""


class ArtifactStateError(ArtifactRepositoryError):
    """Raised when an operation is invalid for the artifact's current lifecycle state."""


class ArtifactConflictError(ArtifactRepositoryError):
    """Raised when registering a storage path collides with a held artifact."""


# -- Data models ------------------------------------------------------------------


@dataclass(frozen=True)
class ArtifactRow:
    artifact_id: str
    team_id: str
    owner_canonical_user_id: str
    owner_agent_id: str
    source_task_id: str
    source_conversation_id: str
    source_tool_name: str
    source_tool_use_id: str
    artifact_kind: str
    storage_path: str
    sha256: str
    media_type: str
    size_bytes: int
    retention_class: str
    state: str
    pre_hold_state: Optional[str]
    created_at_utc: str
    updated_at_utc: str
    soft_deleted_at_utc: Optional[str]
    held_at_utc: Optional[str]
    purged_at_utc: Optional[str]
    file_removed_at_utc: Optional[str]
    metadata_json: str = "{}"
    reference_count: int = 0

    @property
    def metadata(self) -> dict[str, Any]:
        try:
            parsed = json.loads(self.metadata_json or "{}")
            return parsed if isinstance(parsed, dict) else {}
        except (json.JSONDecodeError, TypeError, ValueError):
            return {}


@dataclass(frozen=True)
class ArtifactReferenceRow:
    artifact_id: str
    ref_kind: str
    ref_id: str
    team_id: str
    created_at_utc: str


@dataclass(frozen=True)
class ArtifactAuditEventRow:
    audit_id: str
    artifact_id: str
    team_id: str
    actor_person_id: str
    actor_agent_id: str
    event_type: str
    detail_json: str
    created_at_utc: str

    @property
    def detail(self) -> dict[str, Any]:
        try:
            parsed = json.loads(self.detail_json or "{}")
            return parsed if isinstance(parsed, dict) else {}
        except (json.JSONDecodeError, TypeError, ValueError):
            return {}


@dataclass(frozen=True)
class ArtifactSweepResult:
    soft_deleted_ids: tuple[str, ...] = ()
    purged_ids: tuple[str, ...] = ()
    soft_deleted_details: tuple[tuple[str, str, int], ...] = ()
    purged_details: tuple[tuple[str, str, int], ...] = ()
    dry_run_totals_by_kind: dict[str, tuple[int, int]] = field(default_factory=dict)
    pending_file_removals: tuple[tuple[str, str], ...] = ()
    skipped_durable_count: int = 0
    skipped_referenced_count: int = 0
    audit_rows_pruned: int = 0
    dry_run: bool = False
    details: dict[str, Any] = field(default_factory=dict)


# -- Pure normalization helpers ---------------------------------------------------


def normalize_storage_path(storage_path: str) -> str:
    """Normalize a local artifact path for consistent lookup and protection matching."""
    raw = str(storage_path or "").strip()
    if not raw:
        raise ArtifactInputError("storage_path must be non-empty.")
    return os.path.normpath(raw)


def normalize_retention_class(value: str) -> str:
    normalized = str(value or "").strip().lower()
    if normalized not in VALID_RETENTION_CLASSES:
        raise ArtifactInputError(
            f"Unsupported retention_class {value!r}; expected one of {sorted(VALID_RETENTION_CLASSES)}."
        )
    return normalized


def normalize_ref_kind(value: str) -> str:
    normalized = str(value or "").strip().lower()
    if normalized not in VALID_REF_KINDS:
        raise ArtifactInputError(
            f"Unsupported ref_kind {value!r}; expected one of {sorted(VALID_REF_KINDS)}."
        )
    return normalized


def compute_file_sha256_and_size(path: Path) -> tuple[str, int]:
    """Compute (sha256_hex, size_bytes) for a file or directory manifest safely."""
    target = Path(path)
    if target.is_dir():
        manifest = target / "manifest.json"
        if manifest.is_file():
            target = manifest
        else:
            total = 0
            digest = hashlib.sha256()
            for child in sorted(p for p in target.rglob("*") if p.is_file()):
                rel = child.relative_to(target).as_posix().encode("utf-8")
                digest.update(rel)
                data = child.read_bytes()
                total += len(data)
                digest.update(data)
            return digest.hexdigest(), total
    if not target.is_file():
        return "", 0
    digest = hashlib.sha256()
    total = 0
    with target.open("rb") as handle:
        while True:
            chunk = handle.read(65536)
            if not chunk:
                break
            total += len(chunk)
            digest.update(chunk)
    return digest.hexdigest(), total


_ARTIFACT_PATH_KEYS: frozenset[str] = frozenset(
    {
        "artifact_manifest_path",
        "storage_path",
        "manifest_path",
        "artifact_path",
        "artifact_dir",
    }
)
_ARTIFACT_PATH_REGEX = re.compile(
    r"(?:(?:/|[A-Za-z]:\\)[^\s\"'<>|]+[/\\](?:tool_results|conversation_artifacts)[/\\][^\s\"'<>|,;)\]]+)"
)


def resolve_candidate_storage_paths(storage_path: str) -> list[str]:
    """Return canonical candidate paths matching a direct file, manifest directory, or block file."""
    norm = normalize_storage_path(storage_path)
    candidates = [norm]
    base = os.path.basename(norm)
    if base != "manifest.json":
        as_manifest = os.path.normpath(os.path.join(norm, "manifest.json"))
        if as_manifest not in candidates:
            candidates.append(as_manifest)
        parent_manifest = os.path.normpath(os.path.join(os.path.dirname(norm), "manifest.json"))
        if parent_manifest not in candidates:
            candidates.append(parent_manifest)
    return candidates


def extract_artifact_paths_from_payload(payload: Any) -> list[str]:
    """Recursively extract normalized local artifact storage paths from structured records or text."""
    found: list[str] = []
    seen: set[str] = set()

    def _add(raw: Any) -> None:
        text = str(raw or "").strip()
        if not text:
            return
        try:
            norm = normalize_storage_path(text)
        except ArtifactInputError:
            return
        if norm not in seen:
            seen.add(norm)
            found.append(norm)

    def _scan_string(text: str) -> None:
        if not text:
            return
        for match in _ARTIFACT_PATH_REGEX.findall(text):
            _add(match.rstrip(".,;:!?)"))

    def _walk(node: Any) -> None:
        if node is None:
            return
        if isinstance(node, str):
            _scan_string(node)
            return
        if isinstance(node, Mapping):
            for key, value in node.items():
                key_str = str(key or "")
                if key_str in _ARTIFACT_PATH_KEYS and isinstance(value, str):
                    _add(value)
                elif key_str in {"artifact_paths", "artifact_manifest_paths"} and isinstance(value, (list, tuple, set)):
                    for item in value:
                        if isinstance(item, str):
                            _add(item)
                else:
                    _walk(value)
            return
        if isinstance(node, (list, tuple, set)):
            for item in node:
                _walk(item)

    _walk(payload)
    return found


def _row_val(row: Any, key: str, index: int) -> Any:
    """Read a column by name on mapping/Row objects or by positional index on plain tuples."""
    if isinstance(row, tuple):
        return row[index]
    return row[key]


def _default_audit_cutoff_utc(now_utc: str) -> str:
    dt = datetime.fromisoformat(now_utc.replace("Z", "+00:00"))
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return (dt.astimezone(timezone.utc) - timedelta(days=ARTIFACT_AUDIT_RETENTION_DAYS)).isoformat()


def _insert_audit_in_tx(
    conn: Any,
    dialect: SqlDialect,
    *,
    artifact_id: str,
    team_id: str,
    event_type: str,
    actor_person_id: str = "",
    actor_agent_id: str = "",
    detail: Optional[Mapping[str, Any]] = None,
    created_at_utc: Optional[str] = None,
) -> None:
    b = dialect.bind
    conn.execute(
        f"""
        INSERT INTO {_ARTIFACT_AUDIT_TABLE} (
            audit_id, artifact_id, team_id, actor_person_id, actor_agent_id,
            event_type, detail_json, created_at_utc
        ) VALUES ({b}, {b}, {b}, {b}, {b}, {b}, {b}, {b})
        """,
        (
            new_id("artaudit"),
            artifact_id,
            str(team_id or ""),
            str(actor_person_id or ""),
            str(actor_agent_id or ""),
            str(event_type),
            json.dumps(dict(detail or {}), sort_keys=True, default=str),
            created_at_utc or utc_now_iso(),
        ),
    )


def _insert_ref_ignore_in_tx(
    conn: Any,
    dialect: SqlDialect,
    *,
    artifact_id: str,
    ref_kind: str,
    ref_id: str,
    team_id: str,
    created_at_utc: str,
) -> int:
    b = dialect.bind
    if dialect is POSTGRES:
        cur = conn.execute(
            f"""
            INSERT INTO {_ARTIFACT_REFS_TABLE} (
                artifact_id, ref_kind, ref_id, team_id, created_at_utc
            ) VALUES ({b}, {b}, {b}, {b}, {b})
            ON CONFLICT (artifact_id, ref_kind, ref_id) DO NOTHING
            """,
            (artifact_id, ref_kind, ref_id, team_id, created_at_utc),
        )
    else:
        cur = conn.execute(
            f"""
            INSERT OR IGNORE INTO {_ARTIFACT_REFS_TABLE} (
                artifact_id, ref_kind, ref_id, team_id, created_at_utc
            ) VALUES ({b}, {b}, {b}, {b}, {b})
            """,
            (artifact_id, ref_kind, ref_id, team_id, created_at_utc),
        )
    return max(0, int(getattr(cur, "rowcount", 0) or 0))


# -- Single-writer cross-repository transaction helpers ---------------------------


def acquire_artifact_write_lock_in_tx(conn: Any, dialect: SqlDialect) -> None:
    """Acquire the artifact repository write lock inside an open transaction.

    On PostgreSQL this calls ``pg_advisory_xact_lock(ARTIFACT_REPOSITORY_WRITE_LOCK_KEY)``.
    On SQLite the caller must already hold a ``BEGIN IMMEDIATE`` write transaction.

    Canonical lock order invariant: ALWAYS acquire any ``conversation_threads``
    row lock (for example in ``commit_context_epoch``, ``_delete_active``,
    ``_undo_replace``, or departure hold) BEFORE calling
    ``acquire_artifact_write_lock_in_tx``.
    """
    if dialect is POSTGRES:
        conn.execute("SELECT pg_advisory_xact_lock(%s)", (ARTIFACT_REPOSITORY_WRITE_LOCK_KEY,))


def _owner_scope_sql_clause(
    dialect: SqlDialect,
    *,
    team_id: str = "",
    owner_canonical_user_id: Optional[str] = None,
    team_shared_only: bool = False,
) -> Optional[tuple[str, tuple[Any, ...]]]:
    """Build a strict tenant and owner SQL predicate, or return ``None`` to fail closed.

    Scoping rules:
    - ``team_shared_only=True``: requires non-empty ``team_id`` and matches only
      ``owner_canonical_user_id = ''`` in that team (used for team ``coremem``
      and team-shared Objectives/Plans/epochs).
    - Non-empty ``team_id`` and non-empty ``owner_canonical_user_id``: matches
      ``team_id = ? AND owner_canonical_user_id IN ('', ?)`` (caller's own or
      same-team shared artifacts, never another person's or another team's).
    - Non-empty ``team_id`` with empty owner: matches only
      ``team_id = ? AND owner_canonical_user_id = ''``.
    - Empty ``team_id`` with non-empty ``owner_canonical_user_id`` (for personal
      ``usermem`` facts that are not scoped to one team): matches ONLY
      ``owner_canonical_user_id = ?`` (never team-shared or other people's artifacts).
    - Both empty: returns ``None`` so callers fail closed without global matching.
    """
    b = dialect.bind
    clean_team = str(team_id or "").strip()
    clean_owner = str(owner_canonical_user_id or "").strip()
    if team_shared_only:
        if not clean_team:
            return None
        return f"team_id = {b} AND owner_canonical_user_id = ''", (clean_team,)
    if clean_team and clean_owner:
        return (
            f"team_id = {b} AND owner_canonical_user_id IN ('', {b})",
            (clean_team, clean_owner),
        )
    if clean_team:
        return f"team_id = {b} AND owner_canonical_user_id = ''", (clean_team,)
    if clean_owner:
        return f"owner_canonical_user_id = {b}", (clean_owner,)
    return None


def _lookup_artifact_by_candidates_in_tx(
    conn: Any,
    dialect: SqlDialect,
    norm_path: str,
    *,
    team_id: str = "",
    owner_canonical_user_id: Optional[str] = None,
    team_shared_only: bool = False,
) -> tuple[Optional[Any], Optional[str]]:
    """Find the most recent scoped artifact matching ``norm_path`` or its manifest candidate.

    Returns ``(active_row, inactive_state)``. Fails closed (``(None, None)``)
    when caller tenant/owner scope is missing or does not own the artifact.
    """
    scope = _owner_scope_sql_clause(
        dialect,
        team_id=team_id,
        owner_canonical_user_id=owner_canonical_user_id,
        team_shared_only=team_shared_only,
    )
    if scope is None:
        return None, None
    scope_sql, scope_params = scope
    b = dialect.bind
    candidates = resolve_candidate_storage_paths(norm_path)
    placeholders = ", ".join(b for _ in candidates)
    active = conn.execute(
        f"""
        SELECT artifact_id, team_id, storage_path
        FROM {_ARTIFACTS_TABLE}
        WHERE storage_path IN ({placeholders}) AND {scope_sql} AND state = {b}
        ORDER BY created_at_utc DESC
        LIMIT 1
        """,
        (*candidates, *scope_params, STATE_ACTIVE),
    ).fetchone()
    if active is not None:
        return active, None
    inactive = conn.execute(
        f"""
        SELECT state
        FROM {_ARTIFACTS_TABLE}
        WHERE storage_path IN ({placeholders}) AND {scope_sql} AND state != {b}
        ORDER BY updated_at_utc DESC
        LIMIT 1
        """,
        (*candidates, *scope_params, STATE_ACTIVE),
    ).fetchone()
    if inactive is not None:
        return None, str(inactive[0])
    return None, None


def classify_and_bind_artifact_references_by_paths_in_tx(
    conn: Any,
    dialect: SqlDialect,
    *,
    storage_paths: Sequence[str],
    ref_kind: str,
    ref_id: str,
    team_id: str = "",
    owner_canonical_user_id: Optional[str] = None,
    team_shared_only: bool = False,
) -> tuple[list[str], list[str], list[str]]:
    """Bind active artifacts matching ``storage_paths`` within caller scope and classify missing ones.

    Returns ``(bound_paths, inactive_paths, untracked_paths)`` where:
    - ``bound_paths`` matched an in-scope ``active`` artifact and now hold a live reference;
    - ``inactive_paths`` matched an in-scope tracked artifact in ``soft_deleted``,
      ``held``, or ``purged`` state (safe to drop from new citations);
    - ``untracked_paths`` have no in-scope row in ``artifacts`` (for example
      pre-upgrade legacy files or paths belonging to another person or team).
    """
    normalized_kind = normalize_ref_kind(ref_kind)
    clean_ref_id = str(ref_id or "").strip()
    if not clean_ref_id:
        raise ArtifactInputError("ref_id must be non-empty.")
    if not storage_paths or not table_exists(conn, dialect, _ARTIFACTS_TABLE):
        return [], [], [normalize_storage_path(str(p)) for p in storage_paths if str(p or "").strip()]
    acquire_artifact_write_lock_in_tx(conn, dialect)
    now = utc_now_iso()
    bound: list[str] = []
    inactive: list[str] = []
    untracked: list[str] = []
    seen: set[str] = set()
    for raw_path in storage_paths:
        raw_str = str(raw_path or "").strip()
        if not raw_str:
            continue
        norm_path = normalize_storage_path(raw_str)
        if norm_path in seen:
            continue
        seen.add(norm_path)
        active_row, inactive_state = _lookup_artifact_by_candidates_in_tx(
            conn,
            dialect,
            norm_path,
            team_id=team_id,
            owner_canonical_user_id=owner_canonical_user_id,
            team_shared_only=team_shared_only,
        )
        if active_row is None:
            if inactive_state is not None:
                inactive.append(norm_path)
            else:
                untracked.append(norm_path)
            continue
        _insert_ref_ignore_in_tx(
            conn,
            dialect,
            artifact_id=str(active_row[0]),
            ref_kind=normalized_kind,
            ref_id=clean_ref_id,
            team_id=str(team_id or active_row[1] or ""),
            created_at_utc=now,
        )
        bound.append(norm_path)
    return bound, inactive, untracked


def bind_artifact_references_by_paths_in_tx(
    conn: Any,
    dialect: SqlDialect,
    *,
    storage_paths: Sequence[str],
    ref_kind: str,
    ref_id: str,
    team_id: str = "",
    owner_canonical_user_id: Optional[str] = None,
    team_shared_only: bool = False,
) -> tuple[list[str], list[str]]:
    """Bind references to in-scope active artifacts matching ``storage_paths`` inside the caller's tx.

    Returns ``(bound_paths, missing_or_inactive_paths)``. Only ``active`` artifacts
    visible to the caller's tenant and owner scope receive references.
    """
    bound, inactive, untracked = classify_and_bind_artifact_references_by_paths_in_tx(
        conn,
        dialect,
        storage_paths=storage_paths,
        ref_kind=ref_kind,
        ref_id=ref_id,
        team_id=team_id,
        owner_canonical_user_id=owner_canonical_user_id,
        team_shared_only=team_shared_only,
    )
    return bound, [*inactive, *untracked]


_TERMINAL_OBJECTIVE_STATUS_VALUES: tuple[str, ...] = (
    "satisfied",
    "failed",
    "cancelled",
    "abandoned",
    "deleting",
    "deleted",
)
_TERMINAL_PLAN_STATUS_VALUES: tuple[str, ...] = (
    "completed",
    "failed",
    "cancelled",
    "abandoned",
)
MAX_STANDING_OBJECTIVE_PROTECTED_TASKS = 20
_BOUNDED_TASK_HORIZONS: frozenset[str] = frozenset({"standing", "recurring"})


def _escape_like_literal(value: str) -> str:
    return value.replace("!", "!!").replace("%", "!%").replace("_", "!_")


def objective_protected_task_ids(
    *,
    horizon: Optional[str],
    created_by_task_id: Optional[str] = None,
    promoted_from_task_id: Optional[str] = None,
    related_task_ids: Sequence[Any] = (),
    recovery_task_ids: Sequence[Any] = (),
) -> list[str]:
    """Return task IDs whose offloaded outputs an Objective protects.

    Finite and long-horizon Objectives protect all linked tasks. Standing and
    recurring Objectives protect their creation, promotion, and recovery tasks
    plus the most recent ``MAX_STANDING_OBJECTIVE_PROTECTED_TASKS`` related
    tasks so older periodic run outputs fall back to normal retention cutoffs.
    """
    ids: list[str] = []
    seen: set[str] = set()

    def _add(raw: Any) -> None:
        clean = str(raw or "").strip()
        if clean and clean not in seen:
            seen.add(clean)
            ids.append(clean)

    _add(created_by_task_id)
    _add(promoted_from_task_id)
    for tid in recovery_task_ids or ():
        _add(tid)

    dedup_related: list[str] = []
    seen_rel: set[str] = set()
    for raw_tid in related_task_ids or ():
        clean = str(raw_tid or "").strip()
        if clean and clean not in seen_rel:
            seen_rel.add(clean)
            dedup_related.append(clean)

    norm_horizon = str(horizon or "").strip().lower()
    if norm_horizon in _BOUNDED_TASK_HORIZONS:
        dedup_related = dedup_related[-MAX_STANDING_OBJECTIVE_PROTECTED_TASKS:]
    for tid in dedup_related:
        _add(tid)
    return ids


def plan_protected_task_ids_from_dict(data: Mapping[str, Any]) -> list[str]:
    """Collect task IDs whose offloaded outputs a Plan protects.

    Always protects root, active-execution, source, recovery, plan-step, and
    plan-action task IDs, plus the most recent
    ``MAX_STANDING_OBJECTIVE_PROTECTED_TASKS`` entries of ``related_task_ids``
    so active Plans attached to standing or recurring Objectives do not retain
    every periodic run's artifacts indefinitely.
    """
    ids: list[str] = []
    seen: set[str] = set()

    def _add(raw: Any) -> None:
        clean = str(raw or "").strip()
        if clean and clean not in seen:
            seen.add(clean)
            ids.append(clean)

    _add(data.get("root_task_id"))
    _add(data.get("active_execution_task_id"))
    _add(data.get("source_task_id"))
    for tid in data.get("recovery_task_ids") or ():
        _add(tid)
    for step in data.get("plan_steps") or ():
        if isinstance(step, Mapping):
            _add(step.get("current_step_task_id"))
            for stid in step.get("step_task_ids") or ():
                _add(stid)
    for action in data.get("plan_actions") or ():
        if isinstance(action, Mapping):
            _add(action.get("task_id"))
            _add(action.get("related_task_id"))
            _add(action.get("recovery_task_id"))

    dedup_related: list[str] = []
    seen_rel: set[str] = set()
    for raw_tid in data.get("related_task_ids") or ():
        clean = str(raw_tid or "").strip()
        if clean and clean not in seen_rel:
            seen_rel.add(clean)
            dedup_related.append(clean)
    for tid in dedup_related[-MAX_STANDING_OBJECTIVE_PROTECTED_TASKS:]:
        _add(tid)
    return ids


def resolve_plan_owner_in_tx(
    conn: Any,
    dialect: SqlDialect,
    *,
    objective_id: Optional[str] = None,
    root_conversation_id: Optional[str] = None,
) -> str:
    """Resolve a Plan's canonical owner person from its linked Objective or root conversation."""
    b = dialect.bind
    clean_obj = str(objective_id or "").strip()
    if clean_obj and table_exists(conn, dialect, "objectives"):
        row = conn.execute(
            f"""
            SELECT owner_canonical_user_id
            FROM objectives
            WHERE objective_id = {b}
              AND COALESCE(owner_canonical_user_id, '') != ''
            ORDER BY updated_at DESC
            LIMIT 1
            """,
            (clean_obj,),
        ).fetchone()
        if row is not None:
            owner = str(_row_val(row, "owner_canonical_user_id", 0) or "").strip()
            if owner:
                return owner
    clean_conv = str(root_conversation_id or "").strip()
    if clean_conv and table_exists(conn, dialect, "conversation_threads"):
        row = conn.execute(
            f"""
            SELECT owner_canonical_user_id
            FROM conversation_threads
            WHERE conversation_id = {b}
            LIMIT 1
            """,
            (clean_conv,),
        ).fetchone()
        if row is not None:
            owner = str(_row_val(row, "owner_canonical_user_id", 0) or "").strip()
            if owner:
                return owner
    return ""


def _discover_live_task_owners_in_tx(
    conn: Any,
    dialect: SqlDialect,
    *,
    task_id: str,
    team_ids: Sequence[str],
) -> list[tuple[str, str, str, str]]:
    """Find live durable Objective and Plan record IDs that protect ``task_id``, with ``(kind, ref_id, team_id, owner)``."""
    b = dialect.bind
    like_pattern = f'%"{_escape_like_literal(task_id)}"%'
    clean_teams = sorted({str(t or "").strip() for t in team_ids if str(t or "").strip()})
    targets: list[tuple[str, str, str, str]] = []

    if table_exists(conn, dialect, "objectives"):
        term_marks = ", ".join(b for _ in _TERMINAL_OBJECTIVE_STATUS_VALUES)
        params: list[Any] = list(_TERMINAL_OBJECTIVE_STATUS_VALUES)
        team_clause = ""
        if clean_teams:
            team_marks = ", ".join(b for _ in clean_teams)
            team_clause = f"AND (COALESCE(team_id, '') = '' OR team_id IN ({team_marks})) "
            params.extend(clean_teams)
        params.extend([task_id, task_id, like_pattern])
        rows = conn.execute(
            f"""
            SELECT objective_record_id, team_id, owner_canonical_user_id, objective_data
            FROM objectives
            WHERE status NOT IN ({term_marks})
              {team_clause}AND (
                  created_by_task_id = {b}
                  OR promoted_from_task_id = {b}
                  OR objective_data LIKE {b} ESCAPE '!'
              )
            """,
            tuple(params),
        ).fetchall()
        for row in rows:
            rec_id = str(_row_val(row, "objective_record_id", 0) or "").strip()
            row_team = str(_row_val(row, "team_id", 1) or "").strip()
            row_owner = str(_row_val(row, "owner_canonical_user_id", 2) or "").strip()
            raw_json = _row_val(row, "objective_data", 3)
            if not rec_id or not raw_json:
                continue
            try:
                data = json.loads(str(raw_json))
            except (json.JSONDecodeError, TypeError, ValueError) as exc:
                logger.warning(
                    "Skipping unreadable objective_data during task artifact handoff. "
                    "event=artifact_task_handoff_objective_parse_failed record_id=%s error=%s",
                    rec_id,
                    exc,
                )
                continue
            if not isinstance(data, Mapping):
                continue
            resolved_owner = row_owner or str(data.get("owner_canonical_user_id") or "").strip()
            protected = objective_protected_task_ids(
                horizon=data.get("horizon"),
                created_by_task_id=data.get("created_by_task_id"),
                promoted_from_task_id=data.get("promoted_from_task_id"),
                related_task_ids=data.get("related_task_ids") or (),
                recovery_task_ids=data.get("recovery_task_ids") or (),
            )
            if task_id in protected:
                targets.append((REF_KIND_OBJECTIVE, rec_id, row_team, resolved_owner))

    if table_exists(conn, dialect, "plans"):
        term_marks = ", ".join(b for _ in _TERMINAL_PLAN_STATUS_VALUES)
        params = list(_TERMINAL_PLAN_STATUS_VALUES)
        team_clause = ""
        if clean_teams:
            team_marks = ", ".join(b for _ in clean_teams)
            team_clause = f"AND (COALESCE(team_id, '') = '' OR team_id IN ({team_marks})) "
            params.extend(clean_teams)
        params.extend([task_id, like_pattern])
        rows = conn.execute(
            f"""
            SELECT plan_record_id, team_id, objective_id, root_conversation_id, plan_data
            FROM plans
            WHERE status NOT IN ({term_marks})
              {team_clause}AND (
                  root_task_id = {b}
                  OR plan_data LIKE {b} ESCAPE '!'
              )
            """,
            tuple(params),
        ).fetchall()
        for row in rows:
            rec_id = str(_row_val(row, "plan_record_id", 0) or "").strip()
            row_team = str(_row_val(row, "team_id", 1) or "").strip()
            row_obj_id = str(_row_val(row, "objective_id", 2) or "").strip()
            row_conv_id = str(_row_val(row, "root_conversation_id", 3) or "").strip()
            raw_json = _row_val(row, "plan_data", 4)
            if not rec_id or not raw_json:
                continue
            try:
                data = json.loads(str(raw_json))
            except (json.JSONDecodeError, TypeError, ValueError) as exc:
                logger.warning(
                    "Skipping unreadable plan_data during task artifact handoff. "
                    "event=artifact_task_handoff_plan_parse_failed record_id=%s error=%s",
                    rec_id,
                    exc,
                )
                continue
            if not isinstance(data, Mapping):
                continue
            if task_id in plan_protected_task_ids_from_dict(data):
                plan_owner = resolve_plan_owner_in_tx(
                    conn,
                    dialect,
                    objective_id=row_obj_id or data.get("objective_id"),
                    root_conversation_id=row_conv_id or data.get("root_conversation_id"),
                )
                targets.append((REF_KIND_PLAN, rec_id, row_team, plan_owner))

    return targets


def _handoff_task_artifacts_to_live_owners_in_tx(
    conn: Any,
    dialect: SqlDialect,
    *,
    task_id: str,
    team_id: str = "",
) -> int:
    """Transfer active artifacts produced by ``task_id`` to live owning Objectives/Plans inside the write tx."""
    clean_task = str(task_id or "").strip()
    if (
        not clean_task
        or not table_exists(conn, dialect, _ARTIFACTS_TABLE)
        or not table_exists(conn, dialect, _ARTIFACT_REFS_TABLE)
    ):
        return 0
    b = dialect.bind
    clean_team = str(team_id or "").strip()
    if clean_team:
        art_rows = conn.execute(
            f"""
            SELECT artifact_id, team_id, owner_canonical_user_id
            FROM {_ARTIFACTS_TABLE}
            WHERE state = {b}
              AND team_id = {b}
              AND source_task_id = {b}
            """,
            (STATE_ACTIVE, clean_team, clean_task),
        ).fetchall()
    else:
        art_rows = conn.execute(
            f"""
            SELECT artifact_id, team_id, owner_canonical_user_id
            FROM {_ARTIFACTS_TABLE}
            WHERE state = {b}
              AND source_task_id = {b}
            """,
            (STATE_ACTIVE, clean_task),
        ).fetchall()
    if not art_rows:
        return 0

    artifacts = [
        (
            str(_row_val(r, "artifact_id", 0)),
            str(_row_val(r, "team_id", 1) or "").strip(),
            str(_row_val(r, "owner_canonical_user_id", 2) or "").strip(),
        )
        for r in art_rows
        if _row_val(r, "artifact_id", 0)
    ]
    art_teams = [t for _, t, _ in artifacts if t]

    resolved_targets: list[tuple[str, str, str, str]] = []
    seen_targets: set[tuple[str, str]] = set()
    for disc_kind, disc_ref_id, disc_team, disc_owner in _discover_live_task_owners_in_tx(
        conn,
        dialect,
        task_id=clean_task,
        team_ids=[clean_team] if clean_team else art_teams,
    ):
        if (disc_kind, disc_ref_id) not in seen_targets:
            seen_targets.add((disc_kind, disc_ref_id))
            resolved_targets.append((disc_kind, disc_ref_id, disc_team, disc_owner))

    if not resolved_targets:
        return 0

    now = utc_now_iso()
    inserted = 0
    for aid, art_team, art_owner in artifacts:
        for target_kind, target_ref_id, target_team, target_owner in resolved_targets:
            if not target_team or (art_team and target_team != art_team):
                continue
            if art_owner and target_owner != art_owner:
                continue
            _insert_ref_ignore_in_tx(
                conn,
                dialect,
                artifact_id=aid,
                ref_kind=target_kind,
                ref_id=target_ref_id,
                team_id=target_team or art_team,
                created_at_utc=now,
            )
            inserted += 1
    return inserted


def sync_artifact_references_for_target_in_tx(
    conn: Any,
    dialect: SqlDialect,
    *,
    storage_paths: Sequence[str] = (),
    source_task_ids: Sequence[str] = (),
    ref_kind: str,
    ref_id: str,
    team_id: str = "",
    owner_canonical_user_id: Optional[str] = None,
    team_shared_only: bool = False,
) -> tuple[list[str], list[str]]:
    """Synchronize the exact set of active in-scope artifact references held by ``(ref_kind, ref_id)``.

    Acquires ``ARTIFACT_REPOSITORY_WRITE_LOCK_KEY`` before reading existing
    references or artifacts so PostgreSQL ``READ COMMITTED`` transactions never
    observe stale reference sets across concurrent updates.
    """
    normalized_kind = normalize_ref_kind(ref_kind)
    clean_ref_id = str(ref_id or "").strip()
    if not clean_ref_id or not table_exists(conn, dialect, _ARTIFACTS_TABLE) or not table_exists(
        conn, dialect, _ARTIFACT_REFS_TABLE
    ):
        return [], []
    b = dialect.bind
    clean_paths = [str(p).strip() for p in storage_paths if str(p or "").strip()]
    clean_tasks = sorted({str(t).strip() for t in source_task_ids if str(t or "").strip()})

    # Lock BEFORE reading artifact_references or artifacts to eliminate READ COMMITTED TOCTOU.
    acquire_artifact_write_lock_in_tx(conn, dialect)
    if not clean_paths and not clean_tasks:
        conn.execute(
            f"DELETE FROM {_ARTIFACT_REFS_TABLE} WHERE ref_kind = {b} AND ref_id = {b}",
            (normalized_kind, clean_ref_id),
        )
        return [], []

    now = utc_now_iso()
    desired_aids: dict[str, str] = {}
    bound: list[str] = []
    missing: list[str] = []
    seen: set[str] = set()
    for raw_path in clean_paths:
        norm_path = normalize_storage_path(raw_path)
        if norm_path in seen:
            continue
        seen.add(norm_path)
        active_row, _inactive_state = _lookup_artifact_by_candidates_in_tx(
            conn,
            dialect,
            norm_path,
            team_id=team_id,
            owner_canonical_user_id=owner_canonical_user_id,
            team_shared_only=team_shared_only,
        )
        if active_row is None:
            missing.append(norm_path)
            continue
        aid = str(_row_val(active_row, "artifact_id", 0))
        desired_aids[aid] = str(team_id or _row_val(active_row, "team_id", 1) or "")
        bound.append(norm_path)

    if clean_tasks:
        scope = _owner_scope_sql_clause(
            dialect,
            team_id=team_id,
            owner_canonical_user_id=owner_canonical_user_id,
            team_shared_only=team_shared_only,
        )
        if scope is not None:
            scope_sql, scope_params = scope
            for start in range(0, len(clean_tasks), 200):
                chunk = clean_tasks[start : start + 200]
                marks = ", ".join(b for _ in chunk)
                task_rows = conn.execute(
                    f"""
                    SELECT artifact_id, team_id, storage_path
                    FROM {_ARTIFACTS_TABLE}
                    WHERE state = {b} AND {scope_sql} AND source_task_id IN ({marks})
                    """,
                    (STATE_ACTIVE, *scope_params, *chunk),
                ).fetchall()
                for row in task_rows:
                    aid = str(_row_val(row, "artifact_id", 0))
                    desired_aids[aid] = str(team_id or _row_val(row, "team_id", 1) or "")
                    spath = str(_row_val(row, "storage_path", 2) or "")
                    if spath and spath not in seen:
                        seen.add(spath)
                        bound.append(spath)

    existing_rows = conn.execute(
        f"SELECT artifact_id FROM {_ARTIFACT_REFS_TABLE} WHERE ref_kind = {b} AND ref_id = {b}",
        (normalized_kind, clean_ref_id),
    ).fetchall()
    existing_aids = {str(_row_val(row, "artifact_id", 0)) for row in existing_rows}

    to_delete = sorted(existing_aids - set(desired_aids))
    for start in range(0, len(to_delete), 200):
        chunk = to_delete[start : start + 200]
        placeholders = ", ".join(b for _ in chunk)
        conn.execute(
            f"DELETE FROM {_ARTIFACT_REFS_TABLE} "
            f"WHERE ref_kind = {b} AND ref_id = {b} AND artifact_id IN ({placeholders})",
            (normalized_kind, clean_ref_id, *chunk),
        )
    for aid, resolved_team in desired_aids.items():
        if aid not in existing_aids:
            _insert_ref_ignore_in_tx(
                conn,
                dialect,
                artifact_id=aid,
                ref_kind=normalized_kind,
                ref_id=clean_ref_id,
                team_id=resolved_team,
                created_at_utc=now,
            )
    return bound, missing


def rebind_artifact_references_target_in_tx(
    conn: Any,
    dialect: SqlDialect,
    *,
    ref_kind: str,
    old_ref_id: str,
    new_ref_id: str,
) -> int:
    """Move all ``artifact_references`` from ``(ref_kind, old_ref_id)`` to ``(ref_kind, new_ref_id)`` atomically."""
    normalized_kind = normalize_ref_kind(ref_kind)
    clean_old = str(old_ref_id or "").strip()
    clean_new = str(new_ref_id or "").strip()
    if (
        not clean_old
        or not clean_new
        or clean_old == clean_new
        or not table_exists(conn, dialect, _ARTIFACT_REFS_TABLE)
    ):
        return 0
    b = dialect.bind
    # Lock BEFORE reading artifact_references to prevent READ COMMITTED TOCTOU.
    acquire_artifact_write_lock_in_tx(conn, dialect)
    existing_rows = conn.execute(
        f"""
        SELECT artifact_id, team_id, created_at_utc
        FROM {_ARTIFACT_REFS_TABLE}
        WHERE ref_kind = {b} AND ref_id = {b}
        """,
        (normalized_kind, clean_old),
    ).fetchall()
    if not existing_rows:
        return 0
    for row in existing_rows:
        _insert_ref_ignore_in_tx(
            conn,
            dialect,
            artifact_id=str(_row_val(row, "artifact_id", 0)),
            ref_kind=normalized_kind,
            ref_id=clean_new,
            team_id=str(_row_val(row, "team_id", 1) or ""),
            created_at_utc=str(_row_val(row, "created_at_utc", 2) or utc_now_iso()),
        )
    cur = conn.execute(
        f"DELETE FROM {_ARTIFACT_REFS_TABLE} WHERE ref_kind = {b} AND ref_id = {b}",
        (normalized_kind, clean_old),
    )
    return max(0, int(getattr(cur, "rowcount", 0) or 0))


def _register_or_reactivate_artifact_in_tx(
    conn: Any,
    dialect: SqlDialect,
    *,
    clean_team: str,
    norm_path: str,
    clean_owner: str,
    clean_agent: str,
    source_task_id: str,
    source_conversation_id: str,
    source_tool_name: str,
    source_tool_use_id: str,
    artifact_kind: str,
    sha256: str,
    media_type: str,
    size_bytes: int,
    norm_class: str,
    meta_json: str,
    validated_refs: Sequence[tuple[str, str]],
    now: str,
) -> str:
    """Shared in-tx registration, reactivation, and idempotent update helper."""
    b = dialect.bind
    existing = conn.execute(
        f"""
        SELECT artifact_id, team_id, owner_canonical_user_id, state
        FROM {_ARTIFACTS_TABLE}
        WHERE storage_path = {b} AND state != {b}
        ORDER BY created_at_utc DESC
        LIMIT 1
        """,
        (norm_path, STATE_PURGED),
    ).fetchone()
    if existing is not None:
        existing_id = str(_row_val(existing, "artifact_id", 0))
        existing_team = str(_row_val(existing, "team_id", 1) or "")
        existing_owner = str(_row_val(existing, "owner_canonical_user_id", 2) or "")
        existing_state = str(_row_val(existing, "state", 3) or "")
        if existing_state == STATE_HELD:
            raise ArtifactConflictError(
                f"Storage path {norm_path!r} belongs to held artifact {existing_id} and cannot be overwritten."
            )
        if existing_team != clean_team or existing_owner != clean_owner:
            raise ArtifactConflictError(
                f"Storage path {norm_path!r} belongs to another owner or team and cannot be taken over."
            )
        # Mark any prior unremoved purged tombstones at this path as superseded
        # so a later sweep never unlinks the reactivated/active file on disk.
        conn.execute(
            f"""
            UPDATE {_ARTIFACTS_TABLE}
            SET file_removed_at_utc = {b},
                updated_at_utc = {b}
            WHERE storage_path = {b} AND state = {b} AND file_removed_at_utc IS NULL
            """,
            (now, now, norm_path, STATE_PURGED),
        )
        if existing_state == STATE_SOFT_DELETED:
            conn.execute(
                f"""
                UPDATE {_ARTIFACTS_TABLE}
                SET team_id = {b},
                    owner_canonical_user_id = {b},
                    owner_agent_id = {b},
                    source_task_id = {b},
                    source_conversation_id = {b},
                    source_tool_name = {b},
                    source_tool_use_id = {b},
                    artifact_kind = {b},
                    sha256 = {b},
                    media_type = {b},
                    size_bytes = {b},
                    retention_class = {b},
                    state = {b},
                    soft_deleted_at_utc = NULL,
                    updated_at_utc = {b},
                    metadata_json = {b}
                WHERE artifact_id = {b}
                """,
                (
                    clean_team,
                    clean_owner,
                    clean_agent,
                    str(source_task_id or ""),
                    str(source_conversation_id or ""),
                    str(source_tool_name or ""),
                    str(source_tool_use_id or ""),
                    str(artifact_kind or "tool_result"),
                    str(sha256 or ""),
                    str(media_type or "application/octet-stream"),
                    max(0, int(size_bytes or 0)),
                    norm_class,
                    STATE_ACTIVE,
                    now,
                    meta_json,
                    existing_id,
                ),
            )
            _insert_audit_in_tx(
                conn,
                dialect,
                artifact_id=existing_id,
                team_id=clean_team,
                actor_person_id=clean_owner,
                actor_agent_id=clean_agent,
                event_type="reactivated",
                detail={"sha256": str(sha256 or ""), "retention_class": norm_class},
                created_at_utc=now,
            )
        else:
            # Idempotent re-registration of an active artifact updates digest/size/metadata.
            conn.execute(
                f"""
                UPDATE {_ARTIFACTS_TABLE}
                SET sha256 = CASE WHEN {b} != '' THEN {b} ELSE sha256 END,
                    size_bytes = CASE WHEN {b} > 0 THEN {b} ELSE size_bytes END,
                    media_type = CASE WHEN {b} != '' THEN {b} ELSE media_type END,
                    updated_at_utc = {b},
                    metadata_json = {b}
                WHERE artifact_id = {b}
                """,
                (
                    str(sha256 or ""),
                    str(sha256 or ""),
                    max(0, int(size_bytes or 0)),
                    max(0, int(size_bytes or 0)),
                    str(media_type or ""),
                    str(media_type or ""),
                    now,
                    meta_json,
                    existing_id,
                ),
            )
        artifact_id = existing_id
    else:
        conn.execute(
            f"""
            UPDATE {_ARTIFACTS_TABLE}
            SET file_removed_at_utc = {b},
                updated_at_utc = {b}
            WHERE storage_path = {b} AND state = {b} AND file_removed_at_utc IS NULL
            """,
            (now, now, norm_path, STATE_PURGED),
        )
        artifact_id = new_id("art")
        conn.execute(
            f"""
            INSERT INTO {_ARTIFACTS_TABLE} (
                artifact_id, team_id, owner_canonical_user_id, owner_agent_id,
                source_task_id, source_conversation_id, source_tool_name, source_tool_use_id,
                artifact_kind, storage_path, sha256, media_type, size_bytes,
                retention_class, state, pre_hold_state, created_at_utc, updated_at_utc,
                soft_deleted_at_utc, held_at_utc, purged_at_utc, file_removed_at_utc,
                metadata_json
            ) VALUES (
                {b}, {b}, {b}, {b}, {b}, {b}, {b}, {b}, {b}, {b}, {b}, {b}, {b},
                {b}, {b}, NULL, {b}, {b}, NULL, NULL, NULL, NULL, {b}
            )
            """,
            (
                artifact_id,
                clean_team,
                clean_owner,
                clean_agent,
                str(source_task_id or ""),
                str(source_conversation_id or ""),
                str(source_tool_name or ""),
                str(source_tool_use_id or ""),
                str(artifact_kind or "tool_result"),
                norm_path,
                str(sha256 or ""),
                str(media_type or "application/octet-stream"),
                max(0, int(size_bytes or 0)),
                norm_class,
                STATE_ACTIVE,
                now,
                now,
                meta_json,
            ),
        )
        _insert_audit_in_tx(
            conn,
            dialect,
            artifact_id=artifact_id,
            team_id=clean_team,
            actor_person_id=clean_owner,
            actor_agent_id=clean_agent,
            event_type="registered",
            detail={"retention_class": norm_class, "artifact_kind": str(artifact_kind or "tool_result")},
            created_at_utc=now,
        )
    for norm_rk, clean_rid in validated_refs:
        _insert_ref_ignore_in_tx(
            conn,
            dialect,
            artifact_id=artifact_id,
            ref_kind=norm_rk,
            ref_id=clean_rid,
            team_id=clean_team,
            created_at_utc=now,
        )
    return artifact_id


def register_artifact_in_tx(
    conn: Any,
    dialect: SqlDialect,
    *,
    team_id: str,
    storage_path: str,
    owner_canonical_user_id: str = "",
    owner_agent_id: str = "",
    source_task_id: str = "",
    source_conversation_id: str = "",
    source_tool_name: str = "",
    source_tool_use_id: str = "",
    artifact_kind: str = "conversation_artifact",
    sha256: str = "",
    media_type: str = "text/plain",
    size_bytes: int = 0,
    retention_class: str = RETENTION_SESSION,
    metadata: Optional[Mapping[str, Any]] = None,
    initial_refs: Sequence[tuple[str, str]] = (),
    created_at_utc: Optional[str] = None,
) -> Optional[str]:
    """Register or reactivate an artifact and initial references inside an existing write transaction.

    Returns the registered ``artifact_id``, or ``None`` if the ``artifacts``
    table has not been initialized in this database yet.
    """
    clean_team = str(team_id or "").strip()
    if not clean_team or not table_exists(conn, dialect, _ARTIFACTS_TABLE):
        return None
    norm_path = normalize_storage_path(storage_path)
    norm_class = normalize_retention_class(retention_class)
    clean_owner = str(owner_canonical_user_id or "").strip()
    clean_agent = str(owner_agent_id or "").strip()
    now = created_at_utc or utc_now_iso()
    meta_json = json.dumps(dict(metadata or {}), sort_keys=True, default=str)
    validated_refs: list[tuple[str, str]] = []
    for rk, rid in initial_refs:
        norm_rk = normalize_ref_kind(rk)
        clean_rid = str(rid or "").strip()
        if clean_rid:
            validated_refs.append((norm_rk, clean_rid))
    acquire_artifact_write_lock_in_tx(conn, dialect)
    return _register_or_reactivate_artifact_in_tx(
        conn,
        dialect,
        clean_team=clean_team,
        norm_path=norm_path,
        clean_owner=clean_owner,
        clean_agent=clean_agent,
        source_task_id=str(source_task_id or ""),
        source_conversation_id=str(source_conversation_id or ""),
        source_tool_name=str(source_tool_name or ""),
        source_tool_use_id=str(source_tool_use_id or ""),
        artifact_kind=str(artifact_kind or "conversation_artifact"),
        sha256=str(sha256 or ""),
        media_type=str(media_type or "text/plain"),
        size_bytes=max(0, int(size_bytes or 0)),
        norm_class=norm_class,
        meta_json=meta_json,
        validated_refs=validated_refs,
        now=now,
    )


def release_artifact_references_for_targets_in_tx(
    conn: Any,
    dialect: SqlDialect,
    *,
    ref_kind: str,
    ref_ids: Sequence[str],
    preserve_held_artifacts: bool = False,
) -> int:
    """Release references for ``(ref_kind, ref_id)`` inside the caller's transaction."""
    normalized_kind = normalize_ref_kind(ref_kind)
    clean_ids = sorted({str(rid or "").strip() for rid in ref_ids if str(rid or "").strip()})
    if not clean_ids or not table_exists(conn, dialect, _ARTIFACT_REFS_TABLE):
        return 0
    acquire_artifact_write_lock_in_tx(conn, dialect)
    b = dialect.bind
    skip_held = preserve_held_artifacts and table_exists(conn, dialect, _ARTIFACTS_TABLE)
    total = 0
    for start in range(0, len(clean_ids), 200):
        chunk = clean_ids[start : start + 200]
        placeholders = ", ".join(b for _ in chunk)
        if skip_held:
            cur = conn.execute(
                f"DELETE FROM {_ARTIFACT_REFS_TABLE} "
                f"WHERE ref_kind = {b} AND ref_id IN ({placeholders}) "
                f"AND artifact_id NOT IN (SELECT artifact_id FROM {_ARTIFACTS_TABLE} WHERE state = {b})",
                (normalized_kind, *chunk, STATE_HELD),
            )
        else:
            cur = conn.execute(
                f"DELETE FROM {_ARTIFACT_REFS_TABLE} WHERE ref_kind = {b} AND ref_id IN ({placeholders})",
                (normalized_kind, *chunk),
            )
        total += max(0, int(getattr(cur, "rowcount", 0) or 0))
    return total


def hold_person_artifacts_in_tx(
    conn: Any,
    dialect: SqlDialect,
    *,
    team_id: str,
    person_id: str,
    held_at: Optional[str] = None,
) -> int:
    """Place a departing person's artifacts on hold without unlinking files or dropping references."""
    clean_team = str(team_id or "").strip()
    clean_person = str(person_id or "").strip()
    if not clean_team or not clean_person or not table_exists(conn, dialect, _ARTIFACTS_TABLE):
        return 0
    acquire_artifact_write_lock_in_tx(conn, dialect)
    now = held_at or utc_now_iso()
    b = dialect.bind
    rows = conn.execute(
        f"""
        SELECT artifact_id, state
        FROM {_ARTIFACTS_TABLE}
        WHERE team_id = {b}
          AND owner_canonical_user_id = {b}
          AND state IN ({b}, {b})
        """,
        (clean_team, clean_person, STATE_ACTIVE, STATE_SOFT_DELETED),
    ).fetchall()
    if not rows:
        return 0
    for row in rows:
        aid = str(row[0])
        prior_state = str(row[1])
        conn.execute(
            f"""
            UPDATE {_ARTIFACTS_TABLE}
            SET pre_hold_state = {b},
                state = {b},
                held_at_utc = {b},
                updated_at_utc = {b}
            WHERE artifact_id = {b}
            """,
            (prior_state, STATE_HELD, now, now, aid),
        )
        _insert_audit_in_tx(
            conn,
            dialect,
            artifact_id=aid,
            team_id=clean_team,
            actor_person_id=clean_person,
            event_type="held",
            detail={"pre_hold_state": prior_state},
            created_at_utc=now,
        )
    return len(rows)


def restore_held_person_artifacts_in_tx(
    conn: Any,
    dialect: SqlDialect,
    *,
    team_id: str,
    person_id: str,
    restored_at: Optional[str] = None,
) -> int:
    """Restore a returning person's held artifacts back to their pre-hold state with references intact."""
    clean_team = str(team_id or "").strip()
    clean_person = str(person_id or "").strip()
    if not clean_team or not clean_person or not table_exists(conn, dialect, _ARTIFACTS_TABLE):
        return 0
    acquire_artifact_write_lock_in_tx(conn, dialect)
    now = restored_at or utc_now_iso()
    b = dialect.bind
    rows = conn.execute(
        f"""
        SELECT artifact_id, pre_hold_state
        FROM {_ARTIFACTS_TABLE}
        WHERE team_id = {b}
          AND owner_canonical_user_id = {b}
          AND state = {b}
        """,
        (clean_team, clean_person, STATE_HELD),
    ).fetchall()
    if not rows:
        return 0
    for row in rows:
        aid = str(row[0])
        target_state = str(row[1] or STATE_ACTIVE)
        if target_state not in {STATE_ACTIVE, STATE_SOFT_DELETED}:
            target_state = STATE_ACTIVE
        conn.execute(
            f"""
            UPDATE {_ARTIFACTS_TABLE}
            SET state = {b},
                pre_hold_state = NULL,
                held_at_utc = NULL,
                updated_at_utc = {b}
            WHERE artifact_id = {b}
            """,
            (target_state, now, aid),
        )
        _insert_audit_in_tx(
            conn,
            dialect,
            artifact_id=aid,
            team_id=clean_team,
            actor_person_id=clean_person,
            event_type="hold_restored",
            detail={"restored_state": target_state},
            created_at_utc=now,
        )
    return len(rows)


def list_person_held_or_unremoved_artifact_paths_in_tx(
    conn: Any,
    dialect: SqlDialect,
    *,
    team_id: str,
    person_id: str,
) -> list[str]:
    """Return storage paths for a departed person's held or purged-but-unremoved artifacts."""
    clean_team = str(team_id or "").strip()
    clean_person = str(person_id or "").strip()
    if not clean_team or not clean_person or not table_exists(conn, dialect, _ARTIFACTS_TABLE):
        return []
    b = dialect.bind
    rows = conn.execute(
        f"""
        SELECT DISTINCT storage_path
        FROM {_ARTIFACTS_TABLE}
        WHERE team_id = {b}
          AND owner_canonical_user_id = {b}
          AND (
              state = {b}
              OR (state = {b} AND file_removed_at_utc IS NULL)
          )
        """,
        (clean_team, clean_person, STATE_HELD, STATE_PURGED),
    ).fetchall()
    return [str(_row_val(row, "storage_path", 0)) for row in rows if _row_val(row, "storage_path", 0)]


def purge_held_person_artifacts_in_tx(
    conn: Any,
    dialect: SqlDialect,
    *,
    team_id: str,
    person_id: str,
    purged_at: Optional[str] = None,
) -> list[tuple[str, str]]:
    """Transition expired held artifacts to purged, delete their refs and person audit PII, and return paths to unlink."""
    clean_team = str(team_id or "").strip()
    clean_person = str(person_id or "").strip()
    if not clean_team or not clean_person or not table_exists(conn, dialect, _ARTIFACTS_TABLE):
        return []
    acquire_artifact_write_lock_in_tx(conn, dialect)
    now = purged_at or utc_now_iso()
    b = dialect.bind
    rows = conn.execute(
        f"""
        SELECT artifact_id, storage_path
        FROM {_ARTIFACTS_TABLE}
        WHERE team_id = {b}
          AND owner_canonical_user_id = {b}
          AND state = {b}
        """,
        (clean_team, clean_person, STATE_HELD),
    ).fetchall()
    pending_unlink: list[tuple[str, str]] = []
    artifact_ids: list[str] = []
    for row in rows:
        aid = str(row[0])
        path = str(row[1] or "")
        artifact_ids.append(aid)
        pending_unlink.append((aid, path))
        conn.execute(
            f"""
            UPDATE {_ARTIFACTS_TABLE}
            SET state = {b},
                pre_hold_state = NULL,
                held_at_utc = NULL,
                purged_at_utc = {b},
                updated_at_utc = {b}
            WHERE artifact_id = {b}
            """,
            (STATE_PURGED, now, now, aid),
        )
    if artifact_ids and table_exists(conn, dialect, _ARTIFACT_REFS_TABLE):
        for start in range(0, len(artifact_ids), 200):
            chunk = artifact_ids[start : start + 200]
            placeholders = ", ".join(b for _ in chunk)
            conn.execute(
                f"DELETE FROM {_ARTIFACT_REFS_TABLE} WHERE artifact_id IN ({placeholders})",
                tuple(chunk),
            )
    if table_exists(conn, dialect, _ARTIFACT_AUDIT_TABLE):
        # Remove departing person's audit rows naming them on hold expiry so no personal identifier remains.
        conn.execute(
            f"DELETE FROM {_ARTIFACT_AUDIT_TABLE} WHERE team_id = {b} AND actor_person_id = {b}",
            (clean_team, clean_person),
        )
        if artifact_ids:
            for start in range(0, len(artifact_ids), 200):
                chunk = artifact_ids[start : start + 200]
                placeholders = ", ".join(b for _ in chunk)
                conn.execute(
                    f"DELETE FROM {_ARTIFACT_AUDIT_TABLE} WHERE artifact_id IN ({placeholders})",
                    tuple(chunk),
                )
    return pending_unlink


def purge_person_artifacts_for_history_cleanup_in_tx(
    conn: Any,
    dialect: SqlDialect,
    *,
    team_id: str,
    person_id: str,
    conversation_ids: Sequence[str] = (),
    task_ids: Sequence[str] = (),
    cutoff_utc: Optional[str] = None,
    purged_at: Optional[str] = None,
) -> list[tuple[str, str]]:
    """Mark matching person-owned artifacts purged for history cleanup, returning (artifact_id, storage_path) to unlink.

    Only artifacts owned by ``person_id`` in ``team_id`` matching the cleaned-up
    conversations/tasks (or created before ``cutoff_utc`` when specified) are
    purged, and any still-referenced artifacts owned by live objectives/plans/memory
    are preserved unless their references are solely the cleaned-up tasks/epochs.
    """
    clean_team = str(team_id or "").strip()
    clean_person = str(person_id or "").strip()
    if not clean_team or not clean_person or not table_exists(conn, dialect, _ARTIFACTS_TABLE):
        return []
    acquire_artifact_write_lock_in_tx(conn, dialect)
    now = purged_at or utc_now_iso()
    b = dialect.bind
    clean_convs = sorted({str(c or "").strip() for c in conversation_ids if str(c or "").strip()})
    clean_tasks = sorted({str(t or "").strip() for t in task_ids if str(t or "").strip()})

    # First release task references for the deleted tasks so unreferenced task outputs can be purged.
    if clean_tasks and table_exists(conn, dialect, _ARTIFACT_REFS_TABLE):
        release_artifact_references_for_targets_in_tx(
            conn,
            dialect,
            ref_kind=REF_KIND_TASK,
            ref_ids=clean_tasks,
        )

    matched: dict[str, str] = {}
    if clean_convs:
        cutoff_clause = f"AND a.created_at_utc < {b}" if cutoff_utc else ""
        for start in range(0, len(clean_convs), 200):
            chunk = clean_convs[start : start + 200]
            placeholders = ", ".join(b for _ in chunk)
            params_conv: list[Any] = [clean_team, clean_person, STATE_ACTIVE, STATE_SOFT_DELETED, *chunk]
            if cutoff_utc:
                params_conv.append(cutoff_utc)
            rows = conn.execute(
                f"""
                SELECT a.artifact_id, a.storage_path
                FROM {_ARTIFACTS_TABLE} a
                WHERE a.team_id = {b}
                  AND a.owner_canonical_user_id = {b}
                  AND a.state IN ({b}, {b})
                  AND a.source_conversation_id IN ({placeholders})
                  {cutoff_clause}
                  AND NOT EXISTS (
                      SELECT 1 FROM {_ARTIFACT_REFS_TABLE} r WHERE r.artifact_id = a.artifact_id
                  )
                """,
                tuple(params_conv),
            ).fetchall()
            for row in rows:
                matched[str(row[0])] = str(row[1] or "")
    if clean_tasks:
        for start in range(0, len(clean_tasks), 200):
            chunk = clean_tasks[start : start + 200]
            placeholders = ", ".join(b for _ in chunk)
            rows = conn.execute(
                f"""
                SELECT a.artifact_id, a.storage_path
                FROM {_ARTIFACTS_TABLE} a
                WHERE a.team_id = {b}
                  AND a.owner_canonical_user_id = {b}
                  AND a.state IN ({b}, {b})
                  AND a.source_task_id IN ({placeholders})
                  AND NOT EXISTS (
                      SELECT 1 FROM {_ARTIFACT_REFS_TABLE} r WHERE r.artifact_id = a.artifact_id
                  )
                """,
                (clean_team, clean_person, STATE_ACTIVE, STATE_SOFT_DELETED, *chunk),
            ).fetchall()
            for row in rows:
                matched[str(row[0])] = str(row[1] or "")
    if cutoff_utc and not clean_convs and not clean_tasks:
        rows = conn.execute(
            f"""
            SELECT a.artifact_id, a.storage_path
            FROM {_ARTIFACTS_TABLE} a
            WHERE a.team_id = {b}
              AND a.owner_canonical_user_id = {b}
              AND a.state IN ({b}, {b})
              AND a.created_at_utc < {b}
              AND NOT EXISTS (
                  SELECT 1 FROM {_ARTIFACT_REFS_TABLE} r WHERE r.artifact_id = a.artifact_id
              )
            """,
            (clean_team, clean_person, STATE_ACTIVE, STATE_SOFT_DELETED, cutoff_utc),
        ).fetchall()
        for row in rows:
            matched[str(row[0])] = str(row[1] or "")

    for aid in matched:
        conn.execute(
            f"""
            UPDATE {_ARTIFACTS_TABLE}
            SET state = {b},
                purged_at_utc = {b},
                updated_at_utc = {b}
            WHERE artifact_id = {b}
            """,
            (STATE_PURGED, now, now, aid),
        )
        _insert_audit_in_tx(
            conn,
            dialect,
            artifact_id=aid,
            team_id=clean_team,
            actor_person_id=clean_person,
            event_type="purged",
            detail={"reason": "history_cleanup"},
            created_at_utc=now,
        )

    # Also surface any previously purged rows for this person whose files failed to unlink on a prior attempt.
    for aid, path in list_unremoved_purged_artifacts_in_tx(
        conn,
        dialect,
        team_id=clean_team,
        person_id=clean_person,
        limit=500,
    ):
        matched.setdefault(aid, path)
    return list(matched.items())


def list_unremoved_purged_artifacts_in_tx(
    conn: Any,
    dialect: SqlDialect,
    *,
    team_id: Optional[str] = None,
    person_id: Optional[str] = None,
    limit: int = 500,
) -> list[tuple[str, str]]:
    """List purged artifacts whose files have not yet been confirmed removed on disk."""
    if not table_exists(conn, dialect, _ARTIFACTS_TABLE):
        return []
    b = dialect.bind
    clauses = [
        f"a.state = {b}",
        "a.file_removed_at_utc IS NULL",
        (
            f"NOT EXISTS (SELECT 1 FROM {_ARTIFACTS_TABLE} live "
            f"WHERE live.storage_path = a.storage_path AND live.state != {b})"
        ),
    ]
    params: list[Any] = [STATE_PURGED, STATE_PURGED]
    if team_id:
        clauses.append(f"a.team_id = {b}")
        params.append(team_id)
    if person_id:
        clauses.append(f"a.owner_canonical_user_id = {b}")
        params.append(person_id)
    safe_limit = max(1, min(int(limit or 500), 2000))
    params.append(safe_limit)
    rows = conn.execute(
        f"""
        SELECT a.artifact_id, a.storage_path
        FROM {_ARTIFACTS_TABLE} a
        WHERE {' AND '.join(clauses)}
        ORDER BY a.purged_at_utc ASC, a.artifact_id ASC
        LIMIT {b}
        """,
        tuple(params),
    ).fetchall()
    return [(str(row[0]), str(row[1] or "")) for row in rows]


def mark_artifact_files_removed_in_tx(
    conn: Any,
    dialect: SqlDialect,
    artifact_ids: Sequence[str],
    *,
    removed_at_utc: Optional[str] = None,
    record_audit: bool = True,
) -> int:
    """Record ``file_removed_at_utc`` on purged artifacts after confirming file deletion on disk."""
    clean_ids = sorted({str(aid or "").strip() for aid in artifact_ids if str(aid or "").strip()})
    if not clean_ids or not table_exists(conn, dialect, _ARTIFACTS_TABLE):
        return 0
    acquire_artifact_write_lock_in_tx(conn, dialect)
    now = removed_at_utc or utc_now_iso()
    b = dialect.bind
    updated = 0
    for aid in clean_ids:
        row = conn.execute(
            f"SELECT team_id, owner_canonical_user_id FROM {_ARTIFACTS_TABLE} "
            f"WHERE artifact_id = {b} AND state = {b} AND file_removed_at_utc IS NULL",
            (aid, STATE_PURGED),
        ).fetchone()
        if row is None:
            continue
        cur = conn.execute(
            f"""
            UPDATE {_ARTIFACTS_TABLE}
            SET file_removed_at_utc = {b},
                updated_at_utc = {b}
            WHERE artifact_id = {b} AND state = {b} AND file_removed_at_utc IS NULL
            """,
            (now, now, aid, STATE_PURGED),
        )
        if int(getattr(cur, "rowcount", 0) or 0) > 0:
            updated += 1
            if record_audit:
                _insert_audit_in_tx(
                    conn,
                    dialect,
                    artifact_id=aid,
                    team_id=str(row[0] or ""),
                    event_type="file_removed",
                    created_at_utc=now,
                )
    return updated


def prune_artifact_audit_log_batch_in_tx(
    conn: Any,
    dialect: SqlDialect,
    *,
    cutoff_utc: str,
    limit: int = 500,
) -> int:
    """Delete up to ``limit`` expired ``artifact_audit_log`` rows inside the caller's transaction."""
    if not table_exists(conn, dialect, _ARTIFACT_AUDIT_TABLE):
        return 0
    acquire_artifact_write_lock_in_tx(conn, dialect)
    b = dialect.bind
    safe_limit = max(1, min(int(limit or 500), 2000))
    rows = conn.execute(
        f"""
        SELECT audit_id
        FROM {_ARTIFACT_AUDIT_TABLE}
        WHERE created_at_utc < {b}
        ORDER BY created_at_utc ASC, audit_id ASC
        LIMIT {b}
        """,
        (cutoff_utc, safe_limit),
    ).fetchall()
    ids = [str(row[0]) for row in rows]
    if not ids:
        return 0
    total = 0
    for start in range(0, len(ids), 200):
        chunk = ids[start : start + 200]
        placeholders = ", ".join(b for _ in chunk)
        cur = conn.execute(
            f"DELETE FROM {_ARTIFACT_AUDIT_TABLE} WHERE audit_id IN ({placeholders})",
            tuple(chunk),
        )
        total += max(0, int(getattr(cur, "rowcount", 0) or 0))
    return total


# -- Repository protocol ----------------------------------------------------------


class ArtifactRepository(Protocol):
    def register_artifact(
        self,
        *,
        team_id: str,
        storage_path: str,
        owner_canonical_user_id: str = "",
        owner_agent_id: str = "",
        source_task_id: str = "",
        source_conversation_id: str = "",
        source_tool_name: str = "",
        source_tool_use_id: str = "",
        artifact_kind: str = "tool_result",
        sha256: str = "",
        media_type: str = "application/octet-stream",
        size_bytes: int = 0,
        retention_class: str = RETENTION_TASK,
        metadata: Optional[Mapping[str, Any]] = None,
        initial_refs: Sequence[tuple[str, str]] = (),
        created_at_utc: Optional[str] = None,
    ) -> ArtifactRow: ...

    def get_artifact(
        self,
        artifact_id: str,
        *,
        team_id: Optional[str] = None,
        verified_person_id: Optional[str] = None,
        include_soft_deleted: bool = False,
        include_held: bool = False,
        include_purged: bool = False,
        system_override: bool = False,
    ) -> Optional[ArtifactRow]: ...

    def get_artifact_by_path(
        self,
        storage_path: str,
        *,
        team_id: Optional[str] = None,
        verified_person_id: Optional[str] = None,
        include_soft_deleted: bool = False,
        include_held: bool = False,
        include_purged: bool = False,
        system_override: bool = False,
    ) -> Optional[ArtifactRow]: ...

    def list_artifacts(
        self,
        *,
        team_id: str,
        verified_person_id: Optional[str] = None,
        include_team_shared: bool = True,
        states: Sequence[str] = (STATE_ACTIVE,),
        retention_class: Optional[str] = None,
        source_task_id: Optional[str] = None,
        source_conversation_id: Optional[str] = None,
        exclude_kinds: Sequence[str] = (),
        limit: int = 100,
        system_override: bool = False,
    ) -> list[ArtifactRow]: ...

    def add_reference(
        self,
        artifact_id: str,
        *,
        ref_kind: str,
        ref_id: str,
        team_id: Optional[str] = None,
        verified_person_id: Optional[str] = None,
        system_override: bool = False,
    ) -> bool: ...

    def add_reference_by_path(
        self,
        storage_path: str,
        *,
        ref_kind: str,
        ref_id: str,
        team_id: Optional[str] = None,
        verified_person_id: Optional[str] = None,
        system_override: bool = False,
    ) -> bool: ...

    def release_reference(
        self,
        artifact_id: str,
        *,
        ref_kind: str,
        ref_id: str,
        team_id: Optional[str] = None,
        verified_person_id: Optional[str] = None,
        system_override: bool = False,
    ) -> int: ...

    def release_all_references_for_target(
        self,
        *,
        ref_kind: str,
        ref_id: str,
    ) -> int: ...

    def release_task_references_with_handoff(
        self,
        task_id: str,
        *,
        team_id: str = "",
    ) -> int: ...

    def list_references(
        self,
        artifact_id: str,
        *,
        team_id: Optional[str] = None,
        verified_person_id: Optional[str] = None,
        system_override: bool = False,
    ) -> list[ArtifactReferenceRow]: ...

    def set_retention_class(
        self,
        artifact_id: str,
        retention_class: str,
        *,
        team_id: Optional[str] = None,
        verified_person_id: Optional[str] = None,
        actor_agent_id: str = "",
        system_override: bool = False,
    ) -> ArtifactRow: ...

    def soft_delete_artifact(
        self,
        artifact_id: str,
        *,
        team_id: Optional[str] = None,
        verified_person_id: Optional[str] = None,
        actor_agent_id: str = "",
        system_override: bool = False,
        force_if_referenced: bool = False,
        now_utc: Optional[str] = None,
    ) -> ArtifactRow: ...

    def restore_artifact(
        self,
        artifact_id: str,
        *,
        team_id: Optional[str] = None,
        verified_person_id: Optional[str] = None,
        actor_agent_id: str = "",
        system_override: bool = False,
        now_utc: Optional[str] = None,
    ) -> ArtifactRow: ...

    def sweep_expired_artifacts(
        self,
        *,
        cutoffs_by_class: Mapping[str, str],
        soft_delete_grace_cutoff_utc: str,
        dry_run: bool = False,
        limit: int = 500,
        now_utc: Optional[str] = None,
        audit_cutoff_utc: Optional[str] = None,
    ) -> ArtifactSweepResult: ...

    def mark_artifact_files_removed(
        self,
        artifact_ids: Sequence[str],
        *,
        removed_at_utc: Optional[str] = None,
    ) -> int: ...

    def list_unremoved_purged_artifacts(
        self,
        *,
        team_id: Optional[str] = None,
        person_id: Optional[str] = None,
        limit: int = 500,
    ) -> list[tuple[str, str]]: ...

    def list_protected_storage_paths(
        self,
        *,
        include_states: Sequence[str] = PROTECTED_ARTIFACT_STATES,
    ) -> set[str]: ...

    def is_storage_path_protected(
        self,
        storage_path: str,
        *,
        include_states: Sequence[str] = PROTECTED_ARTIFACT_STATES,
    ) -> bool: ...

    def classify_storage_path_protection(
        self,
        storage_path: str,
    ) -> Optional[str]: ...

    def reconcile_durable_stale_references(
        self,
        *,
        team_id: Optional[str] = None,
        batch_size: int = 500,
    ) -> dict[str, int]: ...

    def list_audit_events(
        self,
        *,
        artifact_id: Optional[str] = None,
        team_id: Optional[str] = None,
        limit: int = 100,
    ) -> list[ArtifactAuditEventRow]: ...


# -- Relational implementation ----------------------------------------------------


class _RelationalArtifactRepository:
    _dialect: SqlDialect
    _logger: logging.Logger

    def _connect(self) -> Any:
        raise NotImplementedError

    @contextmanager
    def _write(self) -> Iterator[Any]:
        with self._connect() as conn:
            if self._dialect is POSTGRES:
                acquire_artifact_write_lock_in_tx(conn, self._dialect)
            else:
                conn.execute("BEGIN IMMEDIATE")
            try:
                yield conn
                conn.commit()
            except Exception:
                conn.rollback()
                raise

    def _init_schema(self) -> None:
        if repositories_are_read_only():
            return
        with self._connect() as conn:
            begin_schema_setup(conn, __name__)
            conn.execute(
                f"""
                CREATE TABLE IF NOT EXISTS {_ARTIFACTS_TABLE} (
                    artifact_id TEXT PRIMARY KEY,
                    team_id TEXT NOT NULL,
                    owner_canonical_user_id TEXT NOT NULL DEFAULT '',
                    owner_agent_id TEXT NOT NULL DEFAULT '',
                    source_task_id TEXT NOT NULL DEFAULT '',
                    source_conversation_id TEXT NOT NULL DEFAULT '',
                    source_tool_name TEXT NOT NULL DEFAULT '',
                    source_tool_use_id TEXT NOT NULL DEFAULT '',
                    artifact_kind TEXT NOT NULL DEFAULT 'tool_result',
                    storage_path TEXT NOT NULL,
                    sha256 TEXT NOT NULL DEFAULT '',
                    media_type TEXT NOT NULL DEFAULT 'application/octet-stream',
                    size_bytes BIGINT NOT NULL DEFAULT 0,
                    retention_class TEXT NOT NULL DEFAULT 'task',
                    state TEXT NOT NULL DEFAULT 'active',
                    pre_hold_state TEXT,
                    created_at_utc TEXT NOT NULL,
                    updated_at_utc TEXT NOT NULL,
                    soft_deleted_at_utc TEXT,
                    held_at_utc TEXT,
                    purged_at_utc TEXT,
                    file_removed_at_utc TEXT,
                    metadata_json TEXT NOT NULL DEFAULT '{{}}'
                )
                """
            )
            for col_name, col_ddl in _REQUIRED_ARTIFACT_COLUMNS:
                ensure_column(conn, _ARTIFACTS_TABLE, col_name, col_ddl, logger=self._logger)
            conn.execute(
                f"""
                CREATE INDEX IF NOT EXISTS idx_artifacts_storage_path
                ON {_ARTIFACTS_TABLE} (storage_path)
                """
            )
            conn.execute(
                f"""
                CREATE INDEX IF NOT EXISTS idx_artifacts_team_owner_state
                ON {_ARTIFACTS_TABLE} (team_id, owner_canonical_user_id, state)
                """
            )
            conn.execute(
                f"""
                CREATE INDEX IF NOT EXISTS idx_artifacts_state_class_created
                ON {_ARTIFACTS_TABLE} (state, retention_class, created_at_utc)
                """
            )
            conn.execute(
                f"""
                CREATE INDEX IF NOT EXISTS idx_artifacts_purged_unremoved
                ON {_ARTIFACTS_TABLE} (state, file_removed_at_utc)
                """
            )
            conn.execute(
                f"""
                CREATE INDEX IF NOT EXISTS idx_artifacts_source_task
                ON {_ARTIFACTS_TABLE} (source_task_id)
                """
            )
            conn.execute(
                f"""
                CREATE INDEX IF NOT EXISTS idx_artifacts_source_conv
                ON {_ARTIFACTS_TABLE} (source_conversation_id)
                """
            )
            conn.execute(
                f"""
                CREATE TABLE IF NOT EXISTS {_ARTIFACT_REFS_TABLE} (
                    artifact_id TEXT NOT NULL,
                    ref_kind TEXT NOT NULL,
                    ref_id TEXT NOT NULL,
                    team_id TEXT NOT NULL DEFAULT '',
                    created_at_utc TEXT NOT NULL,
                    PRIMARY KEY (artifact_id, ref_kind, ref_id)
                )
                """
            )
            conn.execute(
                f"""
                CREATE INDEX IF NOT EXISTS idx_artifact_refs_target
                ON {_ARTIFACT_REFS_TABLE} (ref_kind, ref_id)
                """
            )
            conn.execute(
                f"""
                CREATE INDEX IF NOT EXISTS idx_artifact_refs_artifact
                ON {_ARTIFACT_REFS_TABLE} (artifact_id)
                """
            )
            conn.execute(
                f"""
                CREATE TABLE IF NOT EXISTS {_ARTIFACT_AUDIT_TABLE} (
                    audit_id TEXT PRIMARY KEY,
                    artifact_id TEXT NOT NULL,
                    team_id TEXT NOT NULL DEFAULT '',
                    actor_person_id TEXT NOT NULL DEFAULT '',
                    actor_agent_id TEXT NOT NULL DEFAULT '',
                    event_type TEXT NOT NULL,
                    detail_json TEXT NOT NULL DEFAULT '{{}}',
                    created_at_utc TEXT NOT NULL
                )
                """
            )
            conn.execute(
                f"""
                CREATE INDEX IF NOT EXISTS idx_artifact_audit_artifact
                ON {_ARTIFACT_AUDIT_TABLE} (artifact_id, created_at_utc)
                """
            )
            conn.execute(
                f"""
                CREATE INDEX IF NOT EXISTS idx_artifact_audit_created
                ON {_ARTIFACT_AUDIT_TABLE} (created_at_utc)
                """
            )
            conn.execute(
                f"""
                CREATE INDEX IF NOT EXISTS idx_artifact_audit_actor_person
                ON {_ARTIFACT_AUDIT_TABLE} (actor_person_id)
                """
            )
            conn.commit()

    def _row_to_artifact(self, row: Any, *, ref_count: int = 0) -> ArtifactRow:
        return ArtifactRow(
            artifact_id=str(row["artifact_id"]),
            team_id=str(row["team_id"]),
            owner_canonical_user_id=str(row["owner_canonical_user_id"] or ""),
            owner_agent_id=str(row["owner_agent_id"] or ""),
            source_task_id=str(row["source_task_id"] or ""),
            source_conversation_id=str(row["source_conversation_id"] or ""),
            source_tool_name=str(row["source_tool_name"] or ""),
            source_tool_use_id=str(row["source_tool_use_id"] or ""),
            artifact_kind=str(row["artifact_kind"] or "tool_result"),
            storage_path=str(row["storage_path"]),
            sha256=str(row["sha256"] or ""),
            media_type=str(row["media_type"] or "application/octet-stream"),
            size_bytes=int(row["size_bytes"] or 0),
            retention_class=str(row["retention_class"] or RETENTION_TASK),
            state=str(row["state"] or STATE_ACTIVE),
            pre_hold_state=str(row["pre_hold_state"]) if row["pre_hold_state"] is not None else None,
            created_at_utc=str(row["created_at_utc"]),
            updated_at_utc=str(row["updated_at_utc"]),
            soft_deleted_at_utc=str(row["soft_deleted_at_utc"]) if row["soft_deleted_at_utc"] is not None else None,
            held_at_utc=str(row["held_at_utc"]) if row["held_at_utc"] is not None else None,
            purged_at_utc=str(row["purged_at_utc"]) if row["purged_at_utc"] is not None else None,
            file_removed_at_utc=str(row["file_removed_at_utc"]) if row["file_removed_at_utc"] is not None else None,
            metadata_json=str(row["metadata_json"] or "{}"),
            reference_count=int(ref_count),
        )

    def _count_refs_in_conn(self, conn: Any, artifact_id: str) -> int:
        b = self._dialect.bind
        row = conn.execute(
            f"SELECT COUNT(*) AS cnt FROM {_ARTIFACT_REFS_TABLE} WHERE artifact_id = {b}",
            (artifact_id,),
        ).fetchone()
        return int(row["cnt"] or 0) if row is not None else 0

    def _load_artifact_in_conn(self, conn: Any, artifact_id: str) -> Optional[ArtifactRow]:
        b = self._dialect.bind
        row = conn.execute(
            f"SELECT * FROM {_ARTIFACTS_TABLE} WHERE artifact_id = {b}",
            (artifact_id,),
        ).fetchone()
        if row is None:
            return None
        return self._row_to_artifact(row, ref_count=self._count_refs_in_conn(conn, artifact_id))

    @staticmethod
    def _is_caller_authorized(
        artifact: ArtifactRow,
        *,
        team_id: Optional[str],
        verified_person_id: Optional[str],
        system_override: bool,
    ) -> bool:
        if system_override:
            return True
        clean_team = str(team_id or "").strip()
        if not clean_team or clean_team != artifact.team_id:
            return False
        if artifact.owner_canonical_user_id:
            caller_person = str(verified_person_id or "").strip()
            return bool(caller_person) and caller_person == artifact.owner_canonical_user_id
        return True

    def register_artifact(
        self,
        *,
        team_id: str,
        storage_path: str,
        owner_canonical_user_id: str = "",
        owner_agent_id: str = "",
        source_task_id: str = "",
        source_conversation_id: str = "",
        source_tool_name: str = "",
        source_tool_use_id: str = "",
        artifact_kind: str = "tool_result",
        sha256: str = "",
        media_type: str = "application/octet-stream",
        size_bytes: int = 0,
        retention_class: str = RETENTION_TASK,
        metadata: Optional[Mapping[str, Any]] = None,
        initial_refs: Sequence[tuple[str, str]] = (),
        created_at_utc: Optional[str] = None,
    ) -> ArtifactRow:
        clean_team = str(team_id or "").strip()
        if not clean_team:
            raise ArtifactInputError("team_id must be non-empty.")
        norm_path = normalize_storage_path(storage_path)
        norm_class = normalize_retention_class(retention_class)
        clean_owner = str(owner_canonical_user_id or "").strip()
        clean_agent = str(owner_agent_id or "").strip()
        validated_refs: list[tuple[str, str]] = []
        for rk, rid in initial_refs:
            norm_rk = normalize_ref_kind(rk)
            clean_rid = str(rid or "").strip()
            if not clean_rid:
                raise ArtifactInputError("Reference ref_id must be non-empty.")
            validated_refs.append((norm_rk, clean_rid))
        meta_json = json.dumps(dict(metadata or {}), sort_keys=True, default=str)
        now = created_at_utc or utc_now_iso()

        with self._write() as conn:
            artifact_id = _register_or_reactivate_artifact_in_tx(
                conn,
                self._dialect,
                clean_team=clean_team,
                norm_path=norm_path,
                clean_owner=clean_owner,
                clean_agent=clean_agent,
                source_task_id=str(source_task_id or ""),
                source_conversation_id=str(source_conversation_id or ""),
                source_tool_name=str(source_tool_name or ""),
                source_tool_use_id=str(source_tool_use_id or ""),
                artifact_kind=str(artifact_kind or "tool_result"),
                sha256=str(sha256 or ""),
                media_type=str(media_type or "application/octet-stream"),
                size_bytes=max(0, int(size_bytes or 0)),
                norm_class=norm_class,
                meta_json=meta_json,
                validated_refs=validated_refs,
                now=now,
            )
            loaded = self._load_artifact_in_conn(conn, artifact_id)
            assert loaded is not None
            return loaded

    def get_artifact(
        self,
        artifact_id: str,
        *,
        team_id: Optional[str] = None,
        verified_person_id: Optional[str] = None,
        include_soft_deleted: bool = False,
        include_held: bool = False,
        include_purged: bool = False,
        system_override: bool = False,
    ) -> Optional[ArtifactRow]:
        allowed_states = {STATE_ACTIVE}
        if include_soft_deleted:
            allowed_states.add(STATE_SOFT_DELETED)
        if include_held:
            allowed_states.add(STATE_HELD)
        if include_purged:
            allowed_states.add(STATE_PURGED)
        with self._connect() as conn:
            artifact = self._load_artifact_in_conn(conn, str(artifact_id or "").strip())
        if artifact is None or artifact.state not in allowed_states:
            return None
        if not self._is_caller_authorized(
            artifact,
            team_id=team_id,
            verified_person_id=verified_person_id,
            system_override=system_override,
        ):
            return None
        return artifact

    def get_artifact_by_path(
        self,
        storage_path: str,
        *,
        team_id: Optional[str] = None,
        verified_person_id: Optional[str] = None,
        include_soft_deleted: bool = False,
        include_held: bool = False,
        include_purged: bool = False,
        system_override: bool = False,
    ) -> Optional[ArtifactRow]:
        norm_path = normalize_storage_path(storage_path)
        allowed_states = [STATE_ACTIVE]
        if include_soft_deleted:
            allowed_states.append(STATE_SOFT_DELETED)
        if include_held:
            allowed_states.append(STATE_HELD)
        if include_purged:
            allowed_states.append(STATE_PURGED)
        b = self._dialect.bind
        placeholders = ", ".join(b for _ in allowed_states)
        with self._connect() as conn:
            row = conn.execute(
                f"""
                SELECT * FROM {_ARTIFACTS_TABLE}
                WHERE storage_path = {b} AND state IN ({placeholders})
                ORDER BY CASE WHEN state = {b} THEN 1 ELSE 0 END ASC, created_at_utc DESC
                LIMIT 1
                """,
                (norm_path, *allowed_states, STATE_PURGED),
            ).fetchone()
            if row is None:
                return None
            artifact = self._row_to_artifact(
                row,
                ref_count=self._count_refs_in_conn(conn, str(row["artifact_id"])),
            )
        if not self._is_caller_authorized(
            artifact,
            team_id=team_id,
            verified_person_id=verified_person_id,
            system_override=system_override,
        ):
            return None
        return artifact

    def list_artifacts(
        self,
        *,
        team_id: str,
        verified_person_id: Optional[str] = None,
        include_team_shared: bool = True,
        states: Sequence[str] = (STATE_ACTIVE,),
        retention_class: Optional[str] = None,
        source_task_id: Optional[str] = None,
        source_conversation_id: Optional[str] = None,
        exclude_kinds: Sequence[str] = (),
        limit: int = 100,
        system_override: bool = False,
    ) -> list[ArtifactRow]:
        clean_team = str(team_id or "").strip()
        if not clean_team:
            return []
        valid_states = [s for s in states if s in VALID_ARTIFACT_STATES]
        if not valid_states:
            return []
        b = self._dialect.bind
        clauses = [f"a.team_id = {b}"]
        params: list[Any] = [clean_team]
        state_placeholders = ", ".join(b for _ in valid_states)
        clauses.append(f"a.state IN ({state_placeholders})")
        params.extend(valid_states)
        if not system_override:
            clean_person = str(verified_person_id or "").strip()
            if clean_person and include_team_shared:
                clauses.append(f"(a.owner_canonical_user_id = {b} OR a.owner_canonical_user_id = '')")
                params.append(clean_person)
            elif clean_person:
                clauses.append(f"a.owner_canonical_user_id = {b}")
                params.append(clean_person)
            elif include_team_shared:
                clauses.append("a.owner_canonical_user_id = ''")
            else:
                return []
        if retention_class is not None:
            clauses.append(f"a.retention_class = {b}")
            params.append(normalize_retention_class(retention_class))
        if source_task_id is not None:
            clauses.append(f"a.source_task_id = {b}")
            params.append(str(source_task_id))
        if source_conversation_id is not None:
            clauses.append(f"a.source_conversation_id = {b}")
            params.append(str(source_conversation_id))
        clean_excluded_kinds = [str(k).strip() for k in (exclude_kinds or ()) if str(k or "").strip()]
        if clean_excluded_kinds:
            excl_placeholders = ", ".join(b for _ in clean_excluded_kinds)
            clauses.append(f"a.artifact_kind NOT IN ({excl_placeholders})")
            params.extend(clean_excluded_kinds)
        safe_limit = max(1, min(int(limit or 100), 1000))
        params.append(safe_limit)
        with self._connect() as conn:
            rows = conn.execute(
                f"""
                SELECT a.*,
                       (SELECT COUNT(*) FROM {_ARTIFACT_REFS_TABLE} r WHERE r.artifact_id = a.artifact_id) AS ref_count
                FROM {_ARTIFACTS_TABLE} a
                WHERE {' AND '.join(clauses)}
                ORDER BY a.created_at_utc DESC, a.artifact_id ASC
                LIMIT {b}
                """,
                tuple(params),
            ).fetchall()
        return [self._row_to_artifact(row, ref_count=int(row["ref_count"] or 0)) for row in rows]

    def add_reference(
        self,
        artifact_id: str,
        *,
        ref_kind: str,
        ref_id: str,
        team_id: Optional[str] = None,
        verified_person_id: Optional[str] = None,
        system_override: bool = False,
    ) -> bool:
        """Atomically attach a live reference only if the artifact is ``active`` and authorized."""
        norm_kind = normalize_ref_kind(ref_kind)
        clean_ref_id = str(ref_id or "").strip()
        clean_aid = str(artifact_id or "").strip()
        if not clean_aid or not clean_ref_id:
            raise ArtifactInputError("artifact_id and ref_id must be non-empty.")
        now = utc_now_iso()
        with self._write() as conn:
            artifact = self._load_artifact_in_conn(conn, clean_aid)
            if artifact is None or artifact.state != STATE_ACTIVE:
                return False
            if not self._is_caller_authorized(
                artifact,
                team_id=team_id,
                verified_person_id=verified_person_id,
                system_override=system_override,
            ):
                raise ArtifactAccessDeniedError(
                    f"Caller is not authorized to reference artifact {clean_aid}."
                )
            _insert_ref_ignore_in_tx(
                conn,
                self._dialect,
                artifact_id=clean_aid,
                ref_kind=norm_kind,
                ref_id=clean_ref_id,
                team_id=str(team_id or artifact.team_id or ""),
                created_at_utc=now,
            )
            return True

    def add_reference_by_path(
        self,
        storage_path: str,
        *,
        ref_kind: str,
        ref_id: str,
        team_id: Optional[str] = None,
        verified_person_id: Optional[str] = None,
        system_override: bool = False,
    ) -> bool:
        norm_path = normalize_storage_path(storage_path)
        norm_kind = normalize_ref_kind(ref_kind)
        clean_ref_id = str(ref_id or "").strip()
        if not clean_ref_id:
            raise ArtifactInputError("ref_id must be non-empty.")
        with self._write() as conn:
            if system_override:
                b = self._dialect.bind
                candidates = resolve_candidate_storage_paths(norm_path)
                placeholders = ", ".join(b for _ in candidates)
                clean_team = str(team_id or "").strip()
                if clean_team:
                    row = conn.execute(
                        f"SELECT artifact_id, team_id FROM {_ARTIFACTS_TABLE} "
                        f"WHERE storage_path IN ({placeholders}) AND team_id = {b} AND state = {b} "
                        f"ORDER BY created_at_utc DESC LIMIT 1",
                        (*candidates, clean_team, STATE_ACTIVE),
                    ).fetchone()
                else:
                    row = conn.execute(
                        f"SELECT artifact_id, team_id FROM {_ARTIFACTS_TABLE} "
                        f"WHERE storage_path IN ({placeholders}) AND state = {b} "
                        f"ORDER BY created_at_utc DESC LIMIT 1",
                        (*candidates, STATE_ACTIVE),
                    ).fetchone()
                if row is None:
                    return False
                _insert_ref_ignore_in_tx(
                    conn,
                    self._dialect,
                    artifact_id=str(_row_val(row, "artifact_id", 0)),
                    ref_kind=norm_kind,
                    ref_id=clean_ref_id,
                    team_id=str(clean_team or _row_val(row, "team_id", 1) or ""),
                    created_at_utc=utc_now_iso(),
                )
                return True
            clean_team = str(team_id or "").strip()
            if not clean_team:
                return False
            clean_person = str(verified_person_id or "").strip()
            bound, _ = bind_artifact_references_by_paths_in_tx(
                conn,
                self._dialect,
                storage_paths=[norm_path],
                ref_kind=norm_kind,
                ref_id=clean_ref_id,
                team_id=clean_team,
                owner_canonical_user_id=clean_person or None,
                team_shared_only=(not clean_person),
            )
            return bool(bound)

    def release_reference(
        self,
        artifact_id: str,
        *,
        ref_kind: str,
        ref_id: str,
        team_id: Optional[str] = None,
        verified_person_id: Optional[str] = None,
        system_override: bool = False,
    ) -> int:
        norm_kind = normalize_ref_kind(ref_kind)
        clean_ref_id = str(ref_id or "").strip()
        clean_aid = str(artifact_id or "").strip()
        if not clean_aid or not clean_ref_id:
            return 0
        b = self._dialect.bind
        with self._write() as conn:
            artifact = self._load_artifact_in_conn(conn, clean_aid)
            if artifact is None:
                return 0
            if not self._is_caller_authorized(
                artifact,
                team_id=team_id,
                verified_person_id=verified_person_id,
                system_override=system_override,
            ):
                raise ArtifactAccessDeniedError(
                    f"Caller is not authorized to release references on artifact {clean_aid}."
                )
            cur = conn.execute(
                f"""
                DELETE FROM {_ARTIFACT_REFS_TABLE}
                WHERE artifact_id = {b} AND ref_kind = {b} AND ref_id = {b}
                """,
                (clean_aid, norm_kind, clean_ref_id),
            )
            return max(0, int(getattr(cur, "rowcount", 0) or 0))

    def release_all_references_for_target(
        self,
        *,
        ref_kind: str,
        ref_id: str,
    ) -> int:
        with self._write() as conn:
            return release_artifact_references_for_targets_in_tx(
                conn,
                self._dialect,
                ref_kind=ref_kind,
                ref_ids=[ref_id],
            )

    def release_task_references_with_handoff(
        self,
        task_id: str,
        *,
        team_id: str = "",
    ) -> int:
        """Atomically hand off active task artifacts to live owning Objectives/Plans, then release ``(task, task_id)``."""
        clean_task = str(task_id or "").strip()
        if not clean_task:
            return 0
        with self._write() as conn:
            _handoff_task_artifacts_to_live_owners_in_tx(
                conn,
                self._dialect,
                task_id=clean_task,
                team_id=team_id,
            )
            return release_artifact_references_for_targets_in_tx(
                conn,
                self._dialect,
                ref_kind=REF_KIND_TASK,
                ref_ids=[clean_task],
            )

    def list_references(
        self,
        artifact_id: str,
        *,
        team_id: Optional[str] = None,
        verified_person_id: Optional[str] = None,
        system_override: bool = False,
    ) -> list[ArtifactReferenceRow]:
        clean_aid = str(artifact_id or "").strip()
        if not clean_aid:
            return []
        b = self._dialect.bind
        with self._connect() as conn:
            artifact = self._load_artifact_in_conn(conn, clean_aid)
            if artifact is None:
                return []
            if not self._is_caller_authorized(
                artifact,
                team_id=team_id,
                verified_person_id=verified_person_id,
                system_override=system_override,
            ):
                return []
            rows = conn.execute(
                f"""
                SELECT artifact_id, ref_kind, ref_id, team_id, created_at_utc
                FROM {_ARTIFACT_REFS_TABLE}
                WHERE artifact_id = {b}
                ORDER BY ref_kind ASC, ref_id ASC
                """,
                (clean_aid,),
            ).fetchall()
        return [
            ArtifactReferenceRow(
                artifact_id=str(_row_val(row, "artifact_id", 0)),
                ref_kind=str(_row_val(row, "ref_kind", 1)),
                ref_id=str(_row_val(row, "ref_id", 2)),
                team_id=str(_row_val(row, "team_id", 3) or ""),
                created_at_utc=str(_row_val(row, "created_at_utc", 4)),
            )
            for row in rows
        ]

    def set_retention_class(
        self,
        artifact_id: str,
        retention_class: str,
        *,
        team_id: Optional[str] = None,
        verified_person_id: Optional[str] = None,
        actor_agent_id: str = "",
        system_override: bool = False,
    ) -> ArtifactRow:
        norm_class = normalize_retention_class(retention_class)
        now = utc_now_iso()
        b = self._dialect.bind
        with self._write() as conn:
            artifact = self._load_artifact_in_conn(conn, str(artifact_id or "").strip())
            if artifact is None or artifact.state in {STATE_HELD, STATE_PURGED}:
                raise ArtifactNotFoundError(f"Artifact {artifact_id!r} was not found.")
            if not self._is_caller_authorized(
                artifact,
                team_id=team_id,
                verified_person_id=verified_person_id,
                system_override=system_override,
            ):
                raise ArtifactAccessDeniedError(f"Not authorized to modify artifact {artifact_id!r}.")
            if artifact.retention_class != norm_class:
                conn.execute(
                    f"""
                    UPDATE {_ARTIFACTS_TABLE}
                    SET retention_class = {b}, updated_at_utc = {b}
                    WHERE artifact_id = {b}
                    """,
                    (norm_class, now, artifact.artifact_id),
                )
                _insert_audit_in_tx(
                    conn,
                    self._dialect,
                    artifact_id=artifact.artifact_id,
                    team_id=artifact.team_id,
                    actor_person_id=str(verified_person_id or ""),
                    actor_agent_id=actor_agent_id,
                    event_type="retention_changed",
                    detail={"from": artifact.retention_class, "to": norm_class},
                    created_at_utc=now,
                )
            updated = self._load_artifact_in_conn(conn, artifact.artifact_id)
            assert updated is not None
            return updated

    def soft_delete_artifact(
        self,
        artifact_id: str,
        *,
        team_id: Optional[str] = None,
        verified_person_id: Optional[str] = None,
        actor_agent_id: str = "",
        system_override: bool = False,
        force_if_referenced: bool = False,
        now_utc: Optional[str] = None,
    ) -> ArtifactRow:
        now = now_utc or utc_now_iso()
        b = self._dialect.bind
        with self._write() as conn:
            artifact = self._load_artifact_in_conn(conn, str(artifact_id or "").strip())
            if artifact is None or artifact.state in {STATE_HELD, STATE_PURGED}:
                raise ArtifactNotFoundError(f"Artifact {artifact_id!r} was not found.")
            if not self._is_caller_authorized(
                artifact,
                team_id=team_id,
                verified_person_id=verified_person_id,
                system_override=system_override,
            ):
                raise ArtifactAccessDeniedError(f"Not authorized to delete artifact {artifact_id!r}.")
            if artifact.state == STATE_SOFT_DELETED:
                return artifact
            if artifact.reference_count > 0 and not force_if_referenced:
                raise ArtifactReferencedError(
                    f"Artifact {artifact.artifact_id!r} still has {artifact.reference_count} active reference(s)."
                )
            conn.execute(
                f"""
                UPDATE {_ARTIFACTS_TABLE}
                SET state = {b},
                    soft_deleted_at_utc = {b},
                    updated_at_utc = {b}
                WHERE artifact_id = {b}
                """,
                (STATE_SOFT_DELETED, now, now, artifact.artifact_id),
            )
            _insert_audit_in_tx(
                conn,
                self._dialect,
                artifact_id=artifact.artifact_id,
                team_id=artifact.team_id,
                actor_person_id=str(verified_person_id or ""),
                actor_agent_id=actor_agent_id,
                event_type="soft_deleted",
                detail={"reason": "explicit_delete"},
                created_at_utc=now,
            )
            updated = self._load_artifact_in_conn(conn, artifact.artifact_id)
            assert updated is not None
            return updated

    def restore_artifact(
        self,
        artifact_id: str,
        *,
        team_id: Optional[str] = None,
        verified_person_id: Optional[str] = None,
        actor_agent_id: str = "",
        system_override: bool = False,
        now_utc: Optional[str] = None,
    ) -> ArtifactRow:
        now = now_utc or utc_now_iso()
        b = self._dialect.bind
        with self._write() as conn:
            artifact = self._load_artifact_in_conn(conn, str(artifact_id or "").strip())
            if artifact is None:
                raise ArtifactNotFoundError(f"Artifact {artifact_id!r} was not found.")
            if not self._is_caller_authorized(
                artifact,
                team_id=team_id,
                verified_person_id=verified_person_id,
                system_override=system_override,
            ):
                raise ArtifactAccessDeniedError(f"Not authorized to restore artifact {artifact_id!r}.")
            if artifact.state == STATE_ACTIVE:
                return artifact
            if artifact.state != STATE_SOFT_DELETED:
                raise ArtifactStateError(
                    f"Artifact {artifact.artifact_id!r} is in state {artifact.state!r} and cannot be restored."
                )
            conn.execute(
                f"""
                UPDATE {_ARTIFACTS_TABLE}
                SET state = {b},
                    soft_deleted_at_utc = NULL,
                    updated_at_utc = {b}
                WHERE artifact_id = {b}
                """,
                (STATE_ACTIVE, now, artifact.artifact_id),
            )
            _insert_audit_in_tx(
                conn,
                self._dialect,
                artifact_id=artifact.artifact_id,
                team_id=artifact.team_id,
                actor_person_id=str(verified_person_id or ""),
                actor_agent_id=actor_agent_id,
                event_type="restored",
                created_at_utc=now,
            )
            updated = self._load_artifact_in_conn(conn, artifact.artifact_id)
            assert updated is not None
            return updated

    def sweep_expired_artifacts(
        self,
        *,
        cutoffs_by_class: Mapping[str, str],
        soft_delete_grace_cutoff_utc: str,
        dry_run: bool = False,
        limit: int = 500,
        now_utc: Optional[str] = None,
        audit_cutoff_utc: Optional[str] = None,
    ) -> ArtifactSweepResult:
        """Sweep unreferenced expired artifacts safely under the repository write lock.

        Transitions are strictly atomic:
        1. Unreferenced non-durable ``active`` artifacts older than their class
           cutoff transition to ``soft_deleted`` (recoverable).
        2. Unreferenced ``soft_deleted`` artifacts past ``soft_delete_grace_cutoff_utc``
           transition to ``purged`` (tombstoned before disk unlink).
        3. All ``purged`` artifacts with ``file_removed_at_utc IS NULL`` are
           returned in ``pending_file_removals`` so callers unlink outside the DB
           lock and confirm with ``mark_artifact_files_removed``.
        4. Skipped durable or referenced candidates are counted and logged once
           without writing audit log rows; only state transitions are audited.
        """
        now = now_utc or utc_now_iso()
        effective_audit_cutoff = audit_cutoff_utc or _default_audit_cutoff_utc(now)
        safe_limit = max(1, min(int(limit or 500), 2000))
        b = self._dialect.bind

        normalized_cutoffs: dict[str, str] = {}
        for raw_cls, raw_cutoff in cutoffs_by_class.items():
            cls = normalize_retention_class(raw_cls)
            if cls == RETENTION_DURABLE:
                continue
            cutoff_str = str(raw_cutoff or "").strip()
            if cutoff_str:
                normalized_cutoffs[cls] = cutoff_str

        with self._write() as conn:
            soft_deleted_ids: list[str] = []
            purged_ids: list[str] = []
            soft_deleted_details: list[tuple[str, str, int]] = []
            purged_details: list[tuple[str, str, int]] = []
            skipped_referenced = 0
            skipped_durable = 0

            # Count durable artifacts once for summary logging (never swept, never audited as skips).
            durable_row = conn.execute(
                f"SELECT COUNT(*) AS cnt FROM {_ARTIFACTS_TABLE} WHERE state = {b} AND retention_class = {b}",
                (STATE_ACTIVE, RETENTION_DURABLE),
            ).fetchone()
            skipped_durable = int(durable_row["cnt"] or 0) if durable_row is not None else 0

            remaining = safe_limit
            for cls in sorted(normalized_cutoffs):
                cutoff = normalized_cutoffs[cls]
                ref_skip_row = conn.execute(
                    f"""
                    SELECT COUNT(*) AS cnt
                    FROM {_ARTIFACTS_TABLE} a
                    WHERE a.state = {b}
                      AND a.retention_class = {b}
                      AND a.created_at_utc < {b}
                      AND EXISTS (SELECT 1 FROM {_ARTIFACT_REFS_TABLE} r WHERE r.artifact_id = a.artifact_id)
                    """,
                    (STATE_ACTIVE, cls, cutoff),
                ).fetchone()
                skipped_referenced += int(ref_skip_row["cnt"] or 0) if ref_skip_row is not None else 0

                if remaining <= 0:
                    continue
                candidates = conn.execute(
                    f"""
                    SELECT a.artifact_id, a.team_id, a.artifact_kind, a.size_bytes
                    FROM {_ARTIFACTS_TABLE} a
                    WHERE a.state = {b}
                      AND a.retention_class = {b}
                      AND a.created_at_utc < {b}
                      AND NOT EXISTS (SELECT 1 FROM {_ARTIFACT_REFS_TABLE} r WHERE r.artifact_id = a.artifact_id)
                    ORDER BY a.created_at_utc ASC, a.artifact_id ASC
                    LIMIT {b}
                    """,
                    (STATE_ACTIVE, cls, cutoff, remaining),
                ).fetchall()
                for row in candidates:
                    aid = str(row["artifact_id"])
                    soft_deleted_ids.append(aid)
                    soft_deleted_details.append(
                        (
                            aid,
                            str(_row_val(row, "artifact_kind", 2) or "tool_result"),
                            max(0, int(_row_val(row, "size_bytes", 3) or 0)),
                        )
                    )
                    remaining -= 1
                    if not dry_run:
                        conn.execute(
                            f"""
                            UPDATE {_ARTIFACTS_TABLE}
                            SET state = {b},
                                soft_deleted_at_utc = {b},
                                updated_at_utc = {b}
                            WHERE artifact_id = {b} AND state = {b}
                            """,
                            (STATE_SOFT_DELETED, now, now, aid, STATE_ACTIVE),
                        )
                        _insert_audit_in_tx(
                            conn,
                            self._dialect,
                            artifact_id=aid,
                            team_id=str(_row_val(row, "team_id", 1) or ""),
                            event_type="soft_deleted",
                            detail={"reason": "retention_sweep", "retention_class": cls},
                            created_at_utc=now,
                        )

            # Step 2: transition expired soft_deleted rows past grace cutoff to purged.
            purge_candidates = conn.execute(
                f"""
                SELECT a.artifact_id, a.team_id, a.artifact_kind, a.size_bytes
                FROM {_ARTIFACTS_TABLE} a
                WHERE a.state = {b}
                  AND a.soft_deleted_at_utc IS NOT NULL
                  AND a.soft_deleted_at_utc <= {b}
                  AND NOT EXISTS (SELECT 1 FROM {_ARTIFACT_REFS_TABLE} r WHERE r.artifact_id = a.artifact_id)
                ORDER BY a.soft_deleted_at_utc ASC, a.artifact_id ASC
                LIMIT {b}
                """,
                (STATE_SOFT_DELETED, soft_delete_grace_cutoff_utc, safe_limit),
            ).fetchall()
            for row in purge_candidates:
                aid = str(row["artifact_id"])
                purged_ids.append(aid)
                purged_details.append(
                    (
                        aid,
                        str(_row_val(row, "artifact_kind", 2) or "tool_result"),
                        max(0, int(_row_val(row, "size_bytes", 3) or 0)),
                    )
                )
                if not dry_run:
                    conn.execute(
                        f"""
                        UPDATE {_ARTIFACTS_TABLE}
                        SET state = {b},
                            purged_at_utc = {b},
                            updated_at_utc = {b}
                        WHERE artifact_id = {b} AND state = {b}
                        """,
                        (STATE_PURGED, now, now, aid, STATE_SOFT_DELETED),
                    )
                    _insert_audit_in_tx(
                        conn,
                        self._dialect,
                        artifact_id=aid,
                        team_id=str(_row_val(row, "team_id", 1) or ""),
                        event_type="purged",
                        detail={"reason": "soft_delete_grace_expired"},
                        created_at_utc=now,
                    )

            dry_run_totals_by_kind: dict[str, tuple[int, int]] = {}
            if dry_run:
                for cls, cutoff in sorted(normalized_cutoffs.items()):
                    agg_rows = conn.execute(
                        f"""
                        SELECT COALESCE(a.artifact_kind, 'tool_result') AS kind,
                               COUNT(*) AS cnt,
                               COALESCE(SUM(a.size_bytes), 0) AS total_bytes
                        FROM {_ARTIFACTS_TABLE} a
                        WHERE a.state = {b}
                          AND a.retention_class = {b}
                          AND a.created_at_utc < {b}
                          AND NOT EXISTS (SELECT 1 FROM {_ARTIFACT_REFS_TABLE} r WHERE r.artifact_id = a.artifact_id)
                        GROUP BY COALESCE(a.artifact_kind, 'tool_result')
                        """,
                        (STATE_ACTIVE, cls, cutoff),
                    ).fetchall()
                    for agg in agg_rows:
                        k = str(_row_val(agg, "kind", 0) or "tool_result")
                        prev_c, prev_b = dry_run_totals_by_kind.get(k, (0, 0))
                        dry_run_totals_by_kind[k] = (
                            prev_c + int(_row_val(agg, "cnt", 1) or 0),
                            prev_b + max(0, int(_row_val(agg, "total_bytes", 2) or 0)),
                        )
                purge_agg_rows = conn.execute(
                    f"""
                    SELECT COALESCE(a.artifact_kind, 'tool_result') AS kind,
                           COUNT(*) AS cnt,
                           COALESCE(SUM(a.size_bytes), 0) AS total_bytes
                    FROM {_ARTIFACTS_TABLE} a
                    WHERE a.state = {b}
                      AND a.soft_deleted_at_utc IS NOT NULL
                      AND a.soft_deleted_at_utc <= {b}
                      AND NOT EXISTS (SELECT 1 FROM {_ARTIFACT_REFS_TABLE} r WHERE r.artifact_id = a.artifact_id)
                    GROUP BY COALESCE(a.artifact_kind, 'tool_result')
                    """,
                    (STATE_SOFT_DELETED, soft_delete_grace_cutoff_utc),
                ).fetchall()
                for agg in purge_agg_rows:
                    k = str(_row_val(agg, "kind", 0) or "tool_result")
                    prev_c, prev_b = dry_run_totals_by_kind.get(k, (0, 0))
                    dry_run_totals_by_kind[k] = (
                        prev_c + int(_row_val(agg, "cnt", 1) or 0),
                        prev_b + max(0, int(_row_val(agg, "total_bytes", 2) or 0)),
                    )

            # Step 3: collect all purged artifacts still awaiting confirmed file unlink (crash retry).
            pending_removals = (
                ()
                if dry_run
                else tuple(list_unremoved_purged_artifacts_in_tx(conn, self._dialect, limit=safe_limit))
            )

            # Step 4: prune expired audit log entries.
            audit_pruned = (
                0
                if dry_run
                else prune_artifact_audit_log_batch_in_tx(
                    conn,
                    self._dialect,
                    cutoff_utc=effective_audit_cutoff,
                    limit=safe_limit,
                )
            )

        if skipped_durable or skipped_referenced or soft_deleted_ids or purged_ids or pending_removals:
            self._logger.info(
                "Artifact retention sweep summary. event=artifact_retention_sweep "
                "dry_run=%s soft_deleted=%s purged=%s pending_file_removals=%s "
                "skipped_durable=%s skipped_referenced=%s audit_rows_pruned=%s",
                dry_run,
                len(soft_deleted_ids),
                len(purged_ids),
                len(pending_removals),
                skipped_durable,
                skipped_referenced,
                audit_pruned,
            )

        return ArtifactSweepResult(
            soft_deleted_ids=tuple(soft_deleted_ids),
            purged_ids=tuple(purged_ids),
            soft_deleted_details=tuple(soft_deleted_details),
            purged_details=tuple(purged_details),
            dry_run_totals_by_kind=dry_run_totals_by_kind,
            pending_file_removals=pending_removals,
            skipped_durable_count=skipped_durable,
            skipped_referenced_count=skipped_referenced,
            audit_rows_pruned=audit_pruned,
            dry_run=dry_run,
        )

    def mark_artifact_files_removed(
        self,
        artifact_ids: Sequence[str],
        *,
        removed_at_utc: Optional[str] = None,
    ) -> int:
        with self._write() as conn:
            return mark_artifact_files_removed_in_tx(
                conn,
                self._dialect,
                artifact_ids,
                removed_at_utc=removed_at_utc,
            )

    def list_unremoved_purged_artifacts(
        self,
        *,
        team_id: Optional[str] = None,
        person_id: Optional[str] = None,
        limit: int = 500,
    ) -> list[tuple[str, str]]:
        with self._connect() as conn:
            return list_unremoved_purged_artifacts_in_tx(
                conn,
                self._dialect,
                team_id=team_id,
                person_id=person_id,
                limit=limit,
            )

    def list_protected_storage_paths(
        self,
        *,
        include_states: Sequence[str] = PROTECTED_ARTIFACT_STATES,
    ) -> set[str]:
        valid = [s for s in include_states if s in VALID_ARTIFACT_STATES]
        if not valid:
            return set()
        b = self._dialect.bind
        placeholders = ", ".join(b for _ in valid)
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT DISTINCT storage_path FROM {_ARTIFACTS_TABLE} WHERE state IN ({placeholders})",
                tuple(valid),
            ).fetchall()
        protected: set[str] = set()
        for row in rows:
            raw_path = str(row["storage_path"] or "")
            if not raw_path:
                continue
            norm = os.path.normpath(raw_path)
            protected.add(norm)
            if os.path.basename(norm) == "manifest.json":
                protected.add(os.path.dirname(norm))
        return protected

    def is_storage_path_protected(
        self,
        storage_path: str,
        *,
        include_states: Sequence[str] = PROTECTED_ARTIFACT_STATES,
    ) -> bool:
        candidates = resolve_candidate_storage_paths(storage_path)
        valid = [s for s in include_states if s in VALID_ARTIFACT_STATES]
        if not valid:
            return False
        b = self._dialect.bind
        path_placeholders = ", ".join(b for _ in candidates)
        state_placeholders = ", ".join(b for _ in valid)
        with self._connect() as conn:
            row = conn.execute(
                f"""
                SELECT 1 FROM {_ARTIFACTS_TABLE}
                WHERE storage_path IN ({path_placeholders}) AND state IN ({state_placeholders})
                LIMIT 1
                """,
                (*candidates, *valid),
            ).fetchone()
        return row is not None

    def classify_storage_path_protection(
        self,
        storage_path: str,
    ) -> Optional[str]:
        """Classify why ``storage_path`` is protected from legacy age walks.

        Returns ``"in_use"`` when an active artifact has live references or is
        durable, or is held for a departed person; ``"managed"`` when it is an
        unreferenced active or soft-deleted artifact managed by the artifact
        sweep; or ``None`` when untracked or already purged.
        """
        candidates = resolve_candidate_storage_paths(storage_path)
        valid = tuple(sorted(PROTECTED_ARTIFACT_STATES))
        b = self._dialect.bind
        path_placeholders = ", ".join(b for _ in candidates)
        state_placeholders = ", ".join(b for _ in valid)
        with self._connect() as conn:
            rows = conn.execute(
                f"""
                SELECT a.state,
                       a.retention_class,
                       EXISTS (
                           SELECT 1 FROM {_ARTIFACT_REFS_TABLE} r WHERE r.artifact_id = a.artifact_id
                       ) AS has_refs
                FROM {_ARTIFACTS_TABLE} a
                WHERE a.storage_path IN ({path_placeholders})
                  AND a.state IN ({state_placeholders})
                """,
                (*candidates, *valid),
            ).fetchall()
        if not rows:
            return None
        for row in rows:
            state = str(_row_val(row, "state", 0) or "")
            retention_class = str(_row_val(row, "retention_class", 1) or "")
            has_refs = bool(_row_val(row, "has_refs", 2))
            if state == STATE_HELD or (state == STATE_ACTIVE and (has_refs or retention_class == RETENTION_DURABLE)):
                return "in_use"
        return "managed"

    def _iter_distinct_ref_ids(
        self,
        *,
        ref_kind: str,
        team_id: Optional[str] = None,
        batch_size: int = 500,
    ) -> Iterator[list[str]]:
        """Page through all distinct ``ref_id``s for ``ref_kind`` using a keyset cursor."""
        norm_kind = normalize_ref_kind(ref_kind)
        safe_batch = max(1, min(int(batch_size or 500), 2000))
        b = self._dialect.bind
        clean_team = str(team_id or "").strip()
        cursor = ""
        while True:
            clauses = [f"ref_kind = {b}"]
            params: list[Any] = [norm_kind]
            if clean_team:
                clauses.append(f"team_id = {b}")
                params.append(clean_team)
            if cursor:
                clauses.append(f"ref_id > {b}")
                params.append(cursor)
            params.append(safe_batch)
            with self._connect() as conn:
                rows = conn.execute(
                    f"""
                    SELECT DISTINCT ref_id
                    FROM {_ARTIFACT_REFS_TABLE}
                    WHERE {' AND '.join(clauses)}
                    ORDER BY ref_id ASC
                    LIMIT {b}
                    """,
                    tuple(params),
                ).fetchall()
            page = [str(_row_val(row, "ref_id", 0)) for row in rows if _row_val(row, "ref_id", 0)]
            if not page:
                break
            yield page
            if len(page) < safe_batch:
                break
            cursor = page[-1]

    def _held_ref_ids_from_person_held_rows_in_tx(
        self,
        conn: Any,
        *,
        source_table: str,
        key_field: str,
        candidate_ids: Sequence[str],
    ) -> set[str]:
        """Return candidate reference IDs currently held in ``person_held_rows`` for ``source_table``."""
        if not candidate_ids or not table_exists(conn, self._dialect, "person_held_rows"):
            return set()
        want = {str(cid) for cid in candidate_ids if str(cid or "").strip()}
        if not want:
            return set()
        b = self._dialect.bind
        rows = conn.execute(
            f"SELECT row_json FROM person_held_rows WHERE source_table = {b}",
            (source_table,),
        ).fetchall()
        found: set[str] = set()
        for row in rows:
            raw_json = _row_val(row, "row_json", 0)
            if not raw_json:
                continue
            try:
                payload = json.loads(str(raw_json))
            except (json.JSONDecodeError, TypeError, ValueError) as exc:
                self._logger.warning(
                    "Skipping unreadable person_held_rows payload during artifact reference reconciliation. "
                    "event=artifact_reconcile_held_row_parse_failed source_table=%s error=%s",
                    source_table,
                    exc,
                )
                continue
            if not isinstance(payload, Mapping):
                continue
            val = str(payload.get(key_field) or "").strip()
            if val in want:
                found.add(val)
        return found

    def _stale_durable_ref_ids_for_page(
        self,
        conn: Any,
        *,
        ref_kind: str,
        ref_ids: Sequence[str],
    ) -> list[str]:
        """Classify which ``ref_ids`` are durably proven finished/deleted without consulting process memory."""
        if not ref_ids:
            return []
        b = self._dialect.bind
        marks = ", ".join(b for _ in ref_ids)
        params = tuple(ref_ids)

        if ref_kind == REF_KIND_TASK:
            # Never treat "absent from process memory" as dead: drop a task reference ONLY
            # when durable tables prove it finished AND no active/delegated/unfinished/held record keeps it open.
            terminal_statuses = ("completed", "partial", "failed", "cancelled", "aborted", "timed_out", "timeout")
            term_marks = ", ".join(b for _ in terminal_statuses)
            live_ids: set[str] = set()
            finished_ids: set[str] = set()
            live_ids.update(
                self._held_ref_ids_from_person_held_rows_in_tx(
                    conn,
                    source_table="conversation_task_links",
                    key_field="task_id",
                    candidate_ids=ref_ids,
                )
            )
            if table_exists(conn, self._dialect, "active_task_runtime_records"):
                rows = conn.execute(
                    f"SELECT DISTINCT record_id FROM active_task_runtime_records "
                    f"WHERE section = 'tasks' AND record_id IN ({marks})",
                    params,
                ).fetchall()
                live_ids.update(str(_row_val(r, "record_id", 0)) for r in rows)
            if table_exists(conn, self._dialect, "delegated_tasks"):
                open_statuses = tuple(sorted(OPEN_DELEGATED_STATUSES))
                open_marks = ", ".join(b for _ in open_statuses)
                rows = conn.execute(
                    f"SELECT DISTINCT task_id FROM delegated_tasks "
                    f"WHERE task_id IN ({marks}) AND status IN ({open_marks})",
                    (*params, *open_statuses),
                ).fetchall()
                live_ids.update(str(_row_val(r, "task_id", 0)) for r in rows)
            if table_exists(conn, self._dialect, "conversation_task_links"):
                unfinished_rows = conn.execute(
                    f"SELECT DISTINCT task_id FROM conversation_task_links "
                    f"WHERE task_id IN ({marks}) AND COALESCE(task_status, '') NOT IN ({term_marks})",
                    (*params, *terminal_statuses),
                ).fetchall()
                live_ids.update(str(_row_val(r, "task_id", 0)) for r in unfinished_rows)
                finished_rows = conn.execute(
                    f"SELECT DISTINCT task_id FROM conversation_task_links "
                    f"WHERE task_id IN ({marks}) AND task_status IN ({term_marks})",
                    (*params, *terminal_statuses),
                ).fetchall()
                finished_ids.update(str(_row_val(r, "task_id", 0)) for r in finished_rows)
            if table_exists(conn, self._dialect, "completed_tasks"):
                archived_rows = conn.execute(
                    f"SELECT DISTINCT task_id FROM completed_tasks WHERE task_id IN ({marks})",
                    params,
                ).fetchall()
                finished_ids.update(str(_row_val(r, "task_id", 0)) for r in archived_rows)
            return [rid for rid in ref_ids if rid in finished_ids and rid not in live_ids]

        if ref_kind == REF_KIND_CONTEXT_EPOCH:
            if not table_exists(conn, self._dialect, "conversation_context_epochs"):
                return []
            rows = conn.execute(
                f"SELECT context_epoch_id FROM conversation_context_epochs WHERE context_epoch_id IN ({marks})",
                params,
            ).fetchall()
            present = {str(_row_val(r, "context_epoch_id", 0)) for r in rows}
            present.update(
                self._held_ref_ids_from_person_held_rows_in_tx(
                    conn,
                    source_table="conversation_context_epochs",
                    key_field="context_epoch_id",
                    candidate_ids=ref_ids,
                )
            )
            return [rid for rid in ref_ids if rid not in present]

        if ref_kind == REF_KIND_OBJECTIVE:
            if not table_exists(conn, self._dialect, "objectives"):
                return []
            terminal_obj = ("satisfied", "failed", "cancelled", "abandoned", "deleting", "deleted")
            term_marks = ", ".join(b for _ in terminal_obj)
            rows = conn.execute(
                f"SELECT objective_record_id FROM objectives "
                f"WHERE objective_record_id IN ({marks}) AND status NOT IN ({term_marks})",
                (*params, *terminal_obj),
            ).fetchall()
            live = {str(_row_val(r, "objective_record_id", 0)) for r in rows}
            return [rid for rid in ref_ids if rid not in live]

        if ref_kind == REF_KIND_PLAN:
            if not table_exists(conn, self._dialect, "plans"):
                return []
            terminal_plan = ("completed", "failed", "cancelled", "abandoned")
            term_marks = ", ".join(b for _ in terminal_plan)
            rows = conn.execute(
                f"SELECT plan_record_id FROM plans "
                f"WHERE plan_record_id IN ({marks}) AND status NOT IN ({term_marks})",
                (*params, *terminal_plan),
            ).fetchall()
            live = {str(_row_val(r, "plan_record_id", 0)) for r in rows}
            return [rid for rid in ref_ids if rid not in live]

        if ref_kind == REF_KIND_MEMORY:
            if not table_exists(conn, self._dialect, "pinned_memory_facts_active"):
                return []
            rows = conn.execute(
                f"SELECT fact_uuid FROM pinned_memory_facts_active WHERE fact_uuid IN ({marks})",
                params,
            ).fetchall()
            live = {str(_row_val(r, "fact_uuid", 0)) for r in rows}
            live.update(
                self._held_ref_ids_from_person_held_rows_in_tx(
                    conn,
                    source_table="pinned_memory_facts_active",
                    key_field="fact_uuid",
                    candidate_ids=ref_ids,
                )
            )
            return [rid for rid in ref_ids if rid not in live]

        return []

    def reconcile_durable_stale_references(
        self,
        *,
        team_id: Optional[str] = None,
        batch_size: int = 500,
    ) -> dict[str, int]:
        """Team-scoped, keyset-paged crash repair across all five reference kinds using durable DB tables only."""
        removed: dict[str, int] = {}
        for kind in (
            REF_KIND_TASK,
            REF_KIND_CONTEXT_EPOCH,
            REF_KIND_OBJECTIVE,
            REF_KIND_PLAN,
            REF_KIND_MEMORY,
        ):
            kind_removed = 0
            for page in self._iter_distinct_ref_ids(
                ref_kind=kind,
                team_id=team_id,
                batch_size=batch_size,
            ):
                with self._write() as conn:
                    stale_ids = self._stale_durable_ref_ids_for_page(
                        conn,
                        ref_kind=kind,
                        ref_ids=page,
                    )
                    if not stale_ids:
                        continue
                    if kind == REF_KIND_TASK and table_exists(conn, self._dialect, _ARTIFACTS_TABLE):
                        b = self._dialect.bind
                        marks = ", ".join(b for _ in stale_ids)
                        clean_team = str(team_id or "").strip()
                        if clean_team:
                            owned_rows = conn.execute(
                                f"SELECT DISTINCT source_task_id FROM {_ARTIFACTS_TABLE} "
                                f"WHERE state = {b} AND team_id = {b} AND source_task_id IN ({marks})",
                                (STATE_ACTIVE, clean_team, *stale_ids),
                            ).fetchall()
                        else:
                            owned_rows = conn.execute(
                                f"SELECT DISTINCT source_task_id FROM {_ARTIFACTS_TABLE} "
                                f"WHERE state = {b} AND source_task_id IN ({marks})",
                                (STATE_ACTIVE, *stale_ids),
                            ).fetchall()
                        for owned_row in owned_rows:
                            tid = str(_row_val(owned_row, "source_task_id", 0) or "").strip()
                            if tid:
                                _handoff_task_artifacts_to_live_owners_in_tx(
                                    conn,
                                    self._dialect,
                                    task_id=tid,
                                    team_id=clean_team,
                                )
                    kind_removed += release_artifact_references_for_targets_in_tx(
                        conn,
                        self._dialect,
                        ref_kind=kind,
                        ref_ids=stale_ids,
                        preserve_held_artifacts=True,
                    )
            if kind_removed:
                removed[kind] = kind_removed
        return removed

    def list_audit_events(
        self,
        *,
        artifact_id: Optional[str] = None,
        team_id: Optional[str] = None,
        limit: int = 100,
    ) -> list[ArtifactAuditEventRow]:
        b = self._dialect.bind
        clauses: list[str] = []
        params: list[Any] = []
        if artifact_id is not None:
            clauses.append(f"artifact_id = {b}")
            params.append(str(artifact_id))
        if team_id is not None:
            clauses.append(f"team_id = {b}")
            params.append(str(team_id))
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        safe_limit = max(1, min(int(limit or 100), 1000))
        params.append(safe_limit)
        with self._connect() as conn:
            rows = conn.execute(
                f"""
                SELECT audit_id, artifact_id, team_id, actor_person_id, actor_agent_id,
                       event_type, detail_json, created_at_utc
                FROM {_ARTIFACT_AUDIT_TABLE}
                {where_sql}
                ORDER BY created_at_utc ASC, audit_id ASC
                LIMIT {b}
                """,
                tuple(params),
            ).fetchall()
        return [
            ArtifactAuditEventRow(
                audit_id=str(_row_val(row, "audit_id", 0)),
                artifact_id=str(_row_val(row, "artifact_id", 1)),
                team_id=str(_row_val(row, "team_id", 2) or ""),
                actor_person_id=str(_row_val(row, "actor_person_id", 3) or ""),
                actor_agent_id=str(_row_val(row, "actor_agent_id", 4) or ""),
                event_type=str(_row_val(row, "event_type", 5)),
                detail_json=str(_row_val(row, "detail_json", 6) or "{}"),
                created_at_utc=str(_row_val(row, "created_at_utc", 7)),
            )
            for row in rows
        ]


class SqliteArtifactRepository(SqliteRepositoryMixin, _RelationalArtifactRepository):
    _sqlite_row_factory = sqlite3.Row

    def __init__(self, db_path: str, logger: Optional[logging.Logger] = None) -> None:
        ensure_storage_parent_dir(db_path)
        super().__init__(db_path, logger=logger)


class PostgresArtifactRepository(PostgresRepositoryMixin, _RelationalArtifactRepository):
    _postgres_write_lock_key = ARTIFACT_REPOSITORY_WRITE_LOCK_KEY


def create_artifact_repository(
    settings: StorageSettings,
    *,
    logger: Optional[logging.Logger] = None,
) -> ArtifactRepository:
    """Create the configured SQLite or PostgreSQL artifact repository."""
    return create_backend_repository(
        settings,
        repository_name="ArtifactRepository",
        sqlite_cls=SqliteArtifactRepository,
        postgres_cls=PostgresArtifactRepository,
        logger=logger,
    )


__all__ = [
    "ARTIFACT_AUDIT_RETENTION_DAYS",
    "ArtifactAccessDeniedError",
    "ArtifactAuditEventRow",
    "ArtifactConflictError",
    "ArtifactInputError",
    "ArtifactNotFoundError",
    "ArtifactReferenceRow",
    "ArtifactReferencedError",
    "ArtifactRepository",
    "ArtifactRepositoryError",
    "ArtifactRow",
    "ArtifactStateError",
    "ArtifactSweepResult",
    "DEFAULT_SOFT_DELETE_GRACE_DAYS",
    "MAX_STANDING_OBJECTIVE_PROTECTED_TASKS",
    "NON_TRANSFERABLE_OFFLOAD_ARTIFACT_KINDS",
    "OFFLOADED_TOOL_RESULT_ARTIFACT_KIND",
    "OFFLOADED_WORKER_RESPONSE_ARTIFACT_KIND",
    "PROTECTED_ARTIFACT_STATES",
    "PostgresArtifactRepository",
    "REF_KIND_CONTEXT_EPOCH",
    "REF_KIND_MEMORY",
    "REF_KIND_OBJECTIVE",
    "REF_KIND_PLAN",
    "REF_KIND_TASK",
    "RETENTION_DURABLE",
    "RETENTION_OBJECTIVE",
    "RETENTION_SESSION",
    "RETENTION_TASK",
    "RETENTION_TRANSIENT",
    "STATE_ACTIVE",
    "STATE_HELD",
    "STATE_PURGED",
    "STATE_SOFT_DELETED",
    "SqliteArtifactRepository",
    "VALID_ARTIFACT_STATES",
    "VALID_REF_KINDS",
    "VALID_RETENTION_CLASSES",
    "acquire_artifact_write_lock_in_tx",
    "bind_artifact_references_by_paths_in_tx",
    "classify_and_bind_artifact_references_by_paths_in_tx",
    "compute_file_sha256_and_size",
    "create_artifact_repository",
    "extract_artifact_paths_from_payload",
    "hold_person_artifacts_in_tx",
    "list_person_held_or_unremoved_artifact_paths_in_tx",
    "list_unremoved_purged_artifacts_in_tx",
    "mark_artifact_files_removed_in_tx",
    "normalize_ref_kind",
    "normalize_retention_class",
    "normalize_storage_path",
    "objective_protected_task_ids",
    "plan_protected_task_ids_from_dict",
    "prune_artifact_audit_log_batch_in_tx",
    "purge_held_person_artifacts_in_tx",
    "purge_person_artifacts_for_history_cleanup_in_tx",
    "rebind_artifact_references_target_in_tx",
    "register_artifact_in_tx",
    "release_artifact_references_for_targets_in_tx",
    "resolve_candidate_storage_paths",
    "resolve_plan_owner_in_tx",
    "restore_held_person_artifacts_in_tx",
    "sync_artifact_references_for_target_in_tx",
]
