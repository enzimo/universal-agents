"""The change ledger: which of a person's requests changed which record, in one order.

Why: a person's separate requests can run at the same time, and two of them
can change the same record (personal knowledge pages and memory facts today;
schedules, Objectives, heartbeat items and files as their stores join). A
version check alone ("the record changed since you read it") stops stale
writes but not a request that read the newest version and then changes a
record another request changed while it ran. Separate requests should stop
and check instead, so a store refuses such a change with ``change_conflict``
("rule (b)"). Which change is refused follows the order the database saved
changes and request starts in, never timing luck.

Tables, in the manager database next to the stores that use them:

- ``change_ledger_positions``: one counter per team. Every recorded change
  takes the next position, so all covered stores share one order.
- ``change_ledger``: one row per recorded change: the record (kind and key),
  whether it created, changed or only added to it (a note), the names of the
  fields it set (never their values), who wrote it (``ChangeWriterKind``: a
  person's request, scheduled work, a person, the system), the request and
  person, and the record's version after it.
- ``change_requests``: one row per person's request (its signed context id,
  ``AgentPrincipal.work_id``): its start position on the counter and whether
  it is open, stopped or ended.
- ``change_reviews``: for each request and record, the newest position the
  request was shown in a brief. Changes up to it count as seen.
- ``change_cases``: one per distinct conflict a request met on a record: its
  case id, shown position and state. Escalation counts them, never retries.

A covered store calls ``check_change`` before it writes and ``record_change``
after, on its own open write connection, so the check and the change are
saved together or not at all. Neither commits. The store already holds its
write lock (``BEGIN IMMEDIATE`` in SQLite, its advisory lock in PostgreSQL),
so no other write to the same record can come between the check and the
change. The counter row is updated last: in PostgreSQL its row lock orders
all covered stores' changes, and ``lock_timeout`` bounds the wait for it.

Rule (b), for a writer that is a person's request (the coordination plan's
7.10, revision 4, accepted 2026-10-30):

- A stopped or ended request may not write (``request_closed``): a worker
  still running after its request ended is refused and logged.
- Creating a record and fieldless additions (such as a knowledge note) are
  recorded and never refused by rule (b), and never count against later
  changes: two requests that each add a memory fact or note do not stop each
  other. Field-scoped additions (such as appending an Objective measurement
  point) are never refused against each other or unrelated changes, but they
  do conflict with an overlapping ``CHANGE`` made after the request started
  (such as removing the measurement series or altering its unit or target),
  and they count against a later ``CHANGE`` that overlaps their fields so a
  request cannot silently overwrite or delete a point another open request
  just recorded.
- Changes that count against a request are those made after it started by
  another request, by scheduled work or by a person in the gateway. System
  upkeep never counts, and neither do the request's own tasks (the store's
  version check still applies to them).
- A change the request has not yet seen is refused with ``change_conflict``
  and a brief written here: who changed which fields, the record's current
  values and the request's planned ones. The store saves the review with
  ``save_review`` after its refused transaction rolls back, so the same
  change is not refused twice, while a later one is.
- Once seen, the request may save fields those changes did not set. A change
  that sets one of them, or removes the record, is refused with
  ``needs_person_decision``: only the person decides which to keep.
- Escalation: after ``ESCALATION_CASES`` conflicts on one record within
  ``ESCALATION_WINDOW``, every request's change to it is refused with
  ``needs_person_decision`` until the window has passed.
- Scheduled work is not stopped by rule (b) yet (coordination plan phase R3);
  its changes still count against requests.

Request admission and closure share the task snapshot's write transaction.
A missing request row therefore cannot establish a safe start position and
is refused. PostgreSQL writers lock the request row until their change
commits, so closure waits for an already checked write and later writes see
the closed state.

The operator's switch (``agent.request_conflict_checks``, default on) turns
rule (b) off: a writer with ``checked`` False is refused neither for another
request's change nor for having ended, and its changes are recorded as
unchecked. Unchecked entries never count against a request, so when the
switch is turned on again rule (b) counts only later changes. The stores'
version checks apply either way.

Ledger, review and case rows never leave the instance: the team transfer
does not carry them, and they are pruned after ``LEDGER_RETENTION``. An
instance upgraded in place from 0.9 keeps its ledger table, which lacks the
field names; ``ensure_ledger_tables`` adds that column, and the older entries
count as having set every field.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from enum import StrEnum
from hashlib import sha256
from typing import Any

from pydantic import MISSING

from storage._ports import AUTHORITY_VERIFIER_PORT
from ua_kernel.ports.identity import AuthorityTokenVerifierProtocol, IdentityRejected
from custom_messages.wire.authority_bindings import (
    AuthorityTokenBoundToRootTaskRecord,
    AuthorityTokenRecord,
    is_schedule_permit_binding,
)
from custom_messages.contracts.common_v1 import CALENDAR_DATE_PATTERN
from custom_messages.contracts.runtime_snapshot_v3 import TaskSnapshotRecord
from custom_messages.enums import ChangeRecordKind, ChangeRefusal, ProgressState
from ua_kernel.knowledge.sensitive_content import SensitiveContentRules
from storage.change_ledger_schema import (
    ALL_FIELDS,
    CHANGE_CASES_TABLE,
    CHANGE_REQUESTS_KIND_COLUMN,
    CHANGE_REQUESTS_LAST_ACTIVITY_AT_COLUMN,
    CHANGE_REQUESTS_LAST_ACTIVITY_COLUMN,
    CHANGE_REQUESTS_TITLE_COLUMN,
    CHANGE_REVIEWS_TABLE,
    LAST_ACTIVITY_MAX_CHARS,
    OLDER_ENTRY_FIELDS,
    OPENED_BY_CONFLICT,
    REQUEST_TITLE_MAX_CHARS,
    RequestState,
    ensure_ledger_tables,
)
from storage.config import StorageSettings
from storage.postgres_connection import connect_postgres, ensure_storage_parent_dir
from storage.read_only import repositories_are_read_only
from storage.row_codecs import parse_utc as _parse_utc_codec
from storage.sql_dialect import POSTGRES, SQLITE, SqlDialect, table_exists
from storage.sqlite_connection import connect_sqlite
from ua_kernel.storage_backends import STORAGE_BACKEND_POSTGRES, STORAGE_BACKEND_SQLITE

logger = logging.getLogger(__name__)

# How long a PostgreSQL write waits for the counter row before it fails.
LEDGER_LOCK_TIMEOUT_MS = 5000
# Ledger entries, reviews, cases and closed request rows older than this are
# pruned when a request closes; a request open longer loses rule (b) for
# older changes, while the stores' version checks still apply.
LEDGER_RETENTION = timedelta(days=7)
OPENED_BY_ESCALATION = "escalation"
OPENED_BY_OVERLAP = "overlap"
# Only real person decisions lift record escalation (never expiry or withdrawal).
PERSON_DECIDED_CASE_STATES = frozenset({"kept", "used", "stopped"})
# Maximum length of a sanitized record label stored for R1d turn-start notices.
RECORD_LABEL_LIMIT = 120
# Escalation: this many conflicts on one record within the window make every
# request's change to it wait for the person until the window has passed.
ESCALATION_CASES = 3
ESCALATION_WINDOW = timedelta(hours=1)
# A brief shows at most this many characters of one value.
BRIEF_VALUE_LIMIT = 1000
# A brief lists at most this many of the changes it explains, newest last.
BRIEF_CHANGES_LIMIT = 5


class ChangeWriterKind(StrEnum):
    """Who made a change, from verified identity only."""

    REQUEST = "request"  # an agent working on a person's request (gateway-signed context)
    SCHEDULED = "scheduled"  # scheduled work for a person (scheduler-signed context or schedule run)
    PERSON = "person"  # a person in the gateway's own controls
    SYSTEM = "system"  # work for no person: system upkeep and trusted writers


# Writers whose changes count against a request; system upkeep never does.
COUNTED_WRITERS = (ChangeWriterKind.REQUEST, ChangeWriterKind.SCHEDULED, ChangeWriterKind.PERSON)

# How a brief names who made a change: (writer, same person as the request).
_WRITER_LABELS = {
    (ChangeWriterKind.REQUEST, True): "another of your requests",
    (ChangeWriterKind.REQUEST, False): "another team member's request",
    (ChangeWriterKind.SCHEDULED, True): "one of your scheduled jobs",
    (ChangeWriterKind.SCHEDULED, False): "another team member's scheduled job",
    (ChangeWriterKind.PERSON, True): "you (in the app)",
    (ChangeWriterKind.PERSON, False): "another team member (in the app)",
}
_HIDDEN_VALUE = "(hidden: it looks like a credential or an identity number)"
_SHORTENED_VALUE = " … (shortened; read the record for the rest)"


class ChangeType(StrEnum):
    CREATE = "create"  # the record did not exist
    CHANGE = "change"  # an existing record changed (rule (b) applies)
    APPEND = "append"  # something was added beside it, such as a note; nothing overwritten


@dataclass(frozen=True)
class ChangeWriter:
    """Who writes: ``request_id`` only for a person's request, ``person_id`` for whom the work is."""

    kind: ChangeWriterKind
    request_id: str = ""
    person_id: str = ""
    # False when the operator turned checks between requests off.
    checked: bool = True
    # Unified verified coordination identity (root_task_id / AgentPrincipal.work_id) so
    # team-maintenance SYSTEM writers are isolated from each other and from people (C01).
    coordination_request_id: str = ""

    def __post_init__(self) -> None:
        if self.kind is ChangeWriterKind.REQUEST and not self.request_id:
            raise ValueError("A person's request must carry its request id.")
        if self.kind is ChangeWriterKind.SCHEDULED and self.request_id and not self.person_id:
            raise ValueError("A scheduled run with a work id must name its person.")
        if self.kind in {ChangeWriterKind.PERSON, ChangeWriterKind.SYSTEM} and self.request_id:
            raise ValueError("A request id is only given for a person's request or scheduled run.")

    @property
    def effective_coordination_id(self) -> str:
        return str(self.coordination_request_id or self.request_id or "").strip()


def work_writer(
    *,
    person_id: str,
    request_id: str,
    checked: bool,
    scheduled: bool = False,
    coordination_request_id: str = "",
) -> ChangeWriter:
    """The writer for an agent's work, from its verified identity (``custom_agents.change_writers``).

    A gateway-signed context for a person is ``REQUEST`` with its verified
    ``work_id`` as ``request_id``. A scheduler-signed or permit-backed run for
    a person is ``SCHEDULED`` carrying its verified ``work_id`` as
    ``request_id`` (R3). Work for nobody is ``SYSTEM`` upkeep, carrying its
    verified ``coordination_request_id`` (``work_id``) for shared-work claim
    isolation without counting against change-ledger rule (b) (C01).
    """

    coord_id = str(coordination_request_id or "").strip()
    if scheduled:
        if person_id:
            return ChangeWriter(
                ChangeWriterKind.SCHEDULED,
                request_id=request_id,
                person_id=person_id,
                checked=checked,
                coordination_request_id="" if (request_id and (not coord_id or coord_id == request_id)) else coord_id,
            )
        return ChangeWriter(ChangeWriterKind.SYSTEM, coordination_request_id=coord_id)
    if request_id:
        return ChangeWriter(
            ChangeWriterKind.REQUEST,
            request_id=request_id,
            person_id=person_id,
            checked=checked,
            coordination_request_id="" if (not coord_id or coord_id == request_id) else coord_id,
        )
    if person_id:
        return ChangeWriter(
            ChangeWriterKind.SCHEDULED,
            person_id=person_id,
            checked=checked,
            coordination_request_id=coord_id,
        )
    return ChangeWriter(ChangeWriterKind.SYSTEM, coordination_request_id=coord_id)


class CaseState(StrEnum):
    OPEN = "open"  # the request was shown the brief
    ASKED = "asked"  # ask_about_change opened a person review in the Inbox
    KEPT = "kept"  # person chose keep_current
    USED = "used"  # person chose use_change (single-use tracked by used_at_utc)
    STOPPED = "stopped"  # person chose stop_request
    WITHDRAWN = "withdrawn"  # withdrawn by person message in thread or task end
    EXPIRED = "expired"  # review deadline passed without a decision


@dataclass(frozen=True)
class RecordRef:
    """A record within a team: its kind and a key that stays the same while it exists."""

    kind: ChangeRecordKind
    key: str


@dataclass(frozen=True)
class PlannedChange:
    """One change a store is about to make, described for the ledger and for a brief.

    ``fields`` names what it sets: ``ALL_FIELDS`` for creating or removing the
    record, nothing for a note. ``current`` and ``planned`` give field values
    as text, from saved state the writer's person may read; they only explain
    a refusal, and the ledger stores field names, never values. ``label`` is
    how the record is named to the agent ("personal/trip").
    ``current_version`` is the stored record's current version at check time,
    required for single-use ``Use this change`` matching. ``planned_canonical``
    overrides ``planned`` when the store normalizes structured values for
    canonical digest computation.
    """

    record: RecordRef
    change_type: ChangeType
    label: str = ""
    fields: frozenset[str] = frozenset()
    current: Mapping[str, str] = field(default_factory=dict)
    planned: Mapping[str, str] = field(default_factory=dict)
    current_version: str = ""
    planned_canonical: Mapping[str, Any] | None = None
    # Explicit (resource_key, person_scope) supplied by the covered store from its domain record (C11).
    coordination_key: tuple[str, str] | None = None


def planned_values_digest(fields: Iterable[str], planned_values: Mapping[str, Any]) -> str:
    """Canonical SHA-256 hex digest of a planned change's field names and normalized values."""

    canonical_fields = sorted({str(name) for name in fields})
    canonical_values = {str(key): planned_values[key] for key in sorted(planned_values, key=str)}
    payload = json.dumps(
        {"fields": canonical_fields, "values": canonical_values},
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )
    return sha256(payload.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class PendingReview:
    """What a refused request was shown, saved by the store after its transaction rolls back."""

    team_id: str
    request_id: str
    person_id: str
    record: RecordRef
    shown_position: int
    case_id: str
    at: datetime
    version_shown: str = ""
    planned_fields: tuple[str, ...] = ()
    planned_digest: str = ""
    record_label: str = ""
    brief_json: str = ""
    opened_by: str = OPENED_BY_CONFLICT


@dataclass(frozen=True)
class UnnoticedChange:
    """One record modified by another counted writer after this request's ``noticed_position``."""

    record: RecordRef
    record_label: str
    latest_position: int
    writer_kind: ChangeWriterKind
    writer_label: str
    changed_at_utc: str
    fields: tuple[str, ...]


@dataclass
class ChangeRefused(Exception):
    """A store refused a change; ``reason`` is one of the shared refusal names.

    ``review`` is set when the request was shown a brief; the store passes it
    to ``save_review`` in a transaction of its own.
    """

    reason: ChangeRefusal
    message: str
    details: dict[str, Any] = field(default_factory=dict)
    review: PendingReview | None = None

    def __str__(self) -> str:
        return self.message


@dataclass(frozen=True)
class _CountedChange:
    """A change that counts against a request: one ledger row."""

    position: int
    writer_kind: ChangeWriterKind
    person_id: str
    fields: frozenset[str]
    changed_at: str
    change_type: ChangeType = ChangeType.CHANGE


def current_position(conn: Any, dialect: SqlDialect, team_id: str) -> int:
    row = conn.execute(
        f"SELECT position FROM change_ledger_positions WHERE team_id={dialect.bind}", (team_id,)
    ).fetchone()
    return int(row[0]) if row is not None else 0


def open_request(
    conn: Any,
    dialect: SqlDialect,
    *,
    team_id: str,
    request_id: str,
    person_id: str,
    now: datetime,
    token_digest: str = "",
    root_task_id: str = "",
) -> int:
    """Record that a person's request started now; returns its start position (kept if already open)."""

    p = dialect.bind
    conn.execute(
        f"""
        INSERT INTO change_requests (
            team_id, request_id, person_id, start_position, state, opened_at_utc, token_digest, root_task_id
        ) VALUES ({p}, {p}, {p}, {p}, {p}, {p}, {p}, {p})
        ON CONFLICT (team_id, request_id) DO UPDATE SET
            token_digest = CASE
                WHEN change_requests.token_digest = '' AND excluded.token_digest <> ''
                THEN excluded.token_digest ELSE change_requests.token_digest END,
            root_task_id = CASE
                WHEN change_requests.root_task_id = '' AND excluded.root_task_id <> ''
                THEN excluded.root_task_id ELSE change_requests.root_task_id END
        """,
        (
            team_id,
            request_id,
            person_id,
            current_position(conn, dialect, team_id),
            RequestState.OPEN.value,
            now.isoformat(),
            token_digest,
            root_task_id,
        ),
    )
    row = conn.execute(
        f"SELECT start_position FROM change_requests WHERE team_id={p} AND request_id={p}", (team_id, request_id)
    ).fetchone()
    return int(row[0])


def close_request(
    conn: Any,
    dialect: SqlDialect,
    *,
    team_id: str,
    request_id: str,
    person_id: str,
    state: RequestState,
    now: datetime,
    token_digest: str = "",
    root_task_id: str = "",
) -> None:
    """Mark a request stopped or ended; later writes for it are refused (a missing row is added closed)."""

    if state is RequestState.OPEN:
        raise ValueError("A request is closed as stopped or ended.")
    _set_lock_timeout(conn, dialect)
    p = dialect.bind
    cur = conn.execute(
        f"""
        INSERT INTO change_requests (
            team_id, request_id, person_id, start_position, state, opened_at_utc, closed_at_utc,
            token_digest, root_task_id
        ) VALUES ({p}, {p}, {p}, {p}, {p}, {p}, {p}, {p}, {p})
        ON CONFLICT (team_id, request_id) DO UPDATE SET
            state=excluded.state,
            closed_at_utc=excluded.closed_at_utc,
            token_digest = CASE
                WHEN change_requests.token_digest = '' AND excluded.token_digest <> ''
                THEN excluded.token_digest ELSE change_requests.token_digest END,
            root_task_id = CASE
                WHEN change_requests.root_task_id = '' AND excluded.root_task_id <> ''
                THEN excluded.root_task_id ELSE change_requests.root_task_id END
        WHERE change_requests.state={p}
        """,
        (
            team_id,
            request_id,
            person_id,
            current_position(conn, dialect, team_id),
            state.value,
            now.isoformat(),
            now.isoformat(),
            token_digest,
            root_task_id,
            RequestState.OPEN.value,
        ),
    )
    # C32: run coordination cleanup ONLY when the request actually transitioned into a closed state
    # (or was newly inserted closed); repeat terminal saves are no-ops and never take coordination locks.
    if int(cur.rowcount or 0) > 0:
        from storage import coordination_repository as _coord

        _coord.end_request_coordination_tx(
            conn,
            dialect,
            team_id=team_id,
            request_id=request_id,
            root_task_id=root_task_id,
            now=now,
        )


REQUEST_TERMINAL_STATES: frozenset[ProgressState] = frozenset(
    {
        ProgressState.COMPLETED,
        ProgressState.FAILED,
        ProgressState.CANCELLED,
        ProgressState.ABANDONED,
    }
)
REQUEST_TERMINAL_STATE_VALUES: frozenset[str] = frozenset(state.value for state in REQUEST_TERMINAL_STATES)


def schedule_run_token_digest(context_id: str, permit: AuthorityTokenRecord) -> str:
    """Canonical digest stored in ``change_requests.token_digest`` for a permit-backed scheduled run (C40)."""

    return sha256(f"{context_id}:{permit.model_dump_json()}".encode("utf-8")).hexdigest()


def _table_exists_safe(conn: Any, dialect: SqlDialect, table_name: str) -> bool:
    return table_exists(conn, dialect, table_name)


def _parse_activity_timestamp(raw: str | None, fallback: datetime) -> datetime:
    text = str(raw or "").strip()
    if not text:
        return fallback
    try:
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return fallback
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=fallback.tzinfo)
    return parsed


def _first_problem_line(problem_statement: str | None) -> str:
    for line in str(problem_statement or "").splitlines():
        cleaned = " ".join(line.split()).strip()
        if cleaned:
            return cleaned
    return ""


def _lookup_request_title(
    conn: Any,
    dialect: SqlDialect,
    *,
    kind: str,
    task: TaskSnapshotRecord,
    schedule_id: str | None,
) -> str:
    """Resolve the request's human title from the owning manager-DB table (C17).

    Sources:
    - ``objective_work``: ``objectives.title`` by ``task.meta.objective_id``.
    - ``scheduled_run``: ``scheduled_messages.schedule_name`` by verified ``schedule_id`` or
      ``gateway_context.scheduled_job_id``.
    - ``chat`` and ``parallel_thread``: ``GatewayContext`` carries no subject preview (only the
      opaque ``delivery_ref``), so the title comes from ``conversation_threads.subject_preview``
      by ``task.meta.conversation_id``.
    Fallback for any kind when the source row is absent or blank: first non-empty line of
    ``task.task.problem_statement``.
    """

    p = dialect.bind
    raw_title = ""
    if kind == "objective_work" and task.meta.objective_id and _table_exists_safe(conn, dialect, "objectives"):
        row = conn.execute(
            f"SELECT title FROM objectives WHERE objective_id = {p} LIMIT 1",
            (task.meta.objective_id,),
        ).fetchone()
        if row is not None and row[0]:
            raw_title = str(row[0]).strip()
    elif kind == "scheduled_run" and schedule_id and _table_exists_safe(conn, dialect, "scheduled_messages"):
        row = conn.execute(
            f"SELECT schedule_name FROM scheduled_messages WHERE schedule_id = {p} LIMIT 1",
            (schedule_id,),
        ).fetchone()
        if row is not None and row[0]:
            raw_title = str(row[0]).strip()
    elif task.meta.conversation_id and _table_exists_safe(conn, dialect, "conversation_threads"):
        row = conn.execute(
            f"SELECT subject_preview FROM conversation_threads WHERE conversation_id = {p} LIMIT 1",
            (task.meta.conversation_id,),
        ).fetchone()
        if row is not None and row[0]:
            raw_title = str(row[0]).strip()
    if not raw_title:
        raw_title = _first_problem_line(task.task.problem_statement)
    return " ".join(raw_title.split())[:200]


def _derive_request_registry_metadata(
    conn: Any,
    dialect: SqlDialect,
    *,
    task: TaskSnapshotRecord,
    now: datetime,
    verified_schedule_id: str | None = None,
) -> tuple[str, str, str, datetime]:
    """Derive ``(kind, title, last_activity, last_activity_at)`` from typed snapshot fields and manager-DB lookups (C04, C17).

    ``last_activity`` follows the same precedence as ``team_services.task_activity._latest_activity``:
    newest non-empty ``task.task.execution_history`` summary, then newest ``task.task.task_state``
    transition, then the snapshot's current ``task.state``.
    """

    meta = task.meta
    gateway = meta.gateway_context
    # Note (C21): gateway.heartbeat_source_id identifies the gateway instance on every request
    # (GatewayRequestContextService), never whether a request is a scheduled run. Heartbeat runs
    # carry their schedule's gateway.scheduled_job_id or gateway.schedule_run.
    schedule_id = verified_schedule_id or (gateway.scheduled_job_id if gateway is not None else None)
    if meta.objective_id or meta.objective_work_session_id:
        kind = "objective_work"
    elif (gateway is not None and (gateway.schedule_run is not None or gateway.scheduled_job_id)) or verified_schedule_id:
        kind = "scheduled_run"
    elif gateway is not None and gateway.parallel_thread:
        kind = "parallel_thread"
    else:
        kind = "chat"

    title = _lookup_request_title(conn, dialect, kind=kind, task=task, schedule_id=schedule_id)

    last_activity = ""
    last_activity_at = now
    history = task.task.execution_history
    if history:
        latest = max(history, key=lambda entry: entry.timestamp)
        summary = " ".join(latest.summary.split()).strip()[:500]
        if summary:
            last_activity = summary
            last_activity_at = _parse_activity_timestamp(latest.timestamp, now)
    if not last_activity and task.task.task_state:
        last_state, moment_text = task.task.task_state[-1]
        last_activity = f"Task state changed to {last_state.value}."[:500]
        last_activity_at = _parse_activity_timestamp(moment_text, now)
    if not last_activity:
        last_activity = f"Task state is {task.state.value.replace('_', ' ')}."[:500]
    return kind, title, last_activity, last_activity_at


def update_request_registry_metadata(
    conn: Any,
    dialect: SqlDialect,
    *,
    team_id: str,
    request_id: str,
    kind: str | None = None,
    title: str | None = None,
    last_activity: str | None = None,
    last_activity_at: datetime | str | None = None,
) -> None:
    """Update non-empty coordination registry metadata fields on an existing ``change_requests`` row."""

    p = dialect.bind
    assignments: list[str] = []
    params: list[Any] = []
    if kind is not None and kind.strip():
        assignments.append(f"{CHANGE_REQUESTS_KIND_COLUMN} = {p}")
        params.append(kind.strip())
    if title is not None and title.strip():
        assignments.append(f"{CHANGE_REQUESTS_TITLE_COLUMN} = {p}")
        params.append(title.strip()[:REQUEST_TITLE_MAX_CHARS])
    if last_activity is not None and last_activity.strip():
        assignments.append(f"{CHANGE_REQUESTS_LAST_ACTIVITY_COLUMN} = {p}")
        params.append(last_activity.strip()[:LAST_ACTIVITY_MAX_CHARS])
    if last_activity_at is not None:
        moment = _parse_utc_codec(last_activity_at)
        assignments.append(f"{CHANGE_REQUESTS_LAST_ACTIVITY_AT_COLUMN} = {p}")
        params.append(moment.isoformat())
    if not assignments:
        return
    params.extend((team_id, request_id))
    conn.execute(
        f"UPDATE change_requests SET {', '.join(assignments)} WHERE team_id = {p} AND request_id = {p}",
        tuple(params),
    )


def _sync_request_registry_metadata(
    conn: Any,
    dialect: SqlDialect,
    *,
    team_id: str,
    request_id: str,
    task: TaskSnapshotRecord,
    now: datetime,
    verified_schedule_id: str | None = None,
) -> None:
    from storage import coordination_repository as _coord

    if not _coord.coordination_tables_present(conn, dialect):
        return
    kind, title, last_activity, last_activity_at = _derive_request_registry_metadata(
        conn,
        dialect,
        task=task,
        now=now,
        verified_schedule_id=verified_schedule_id,
    )
    update_request_registry_metadata(
        conn,
        dialect,
        team_id=team_id,
        request_id=request_id,
        kind=kind,
        title=title,
        last_activity=last_activity,
        last_activity_at=last_activity_at,
    )


def record_task_request_state(
    conn: Any,
    dialect: SqlDialect,
    *,
    team_id: str | None,
    task: TaskSnapshotRecord,
    now: datetime,
    verifier: AuthorityTokenVerifierProtocol | None = None,
    previous_state: ProgressState | None = None,
) -> None:
    """Save a root request or person scheduled run's lifecycle with its task (R1, R3, C01).

    On first save, verifies the signed gateway or scheduler authority token (or
    permit-backed ``ScheduleRunIdentityV1``) before opening ``change_requests``.
    Subsequent saves, restarts, and takeovers reuse the durable
    ``(team_id, request_id, person_id, token_digest)`` proof stored in
    ``change_requests`` (C17/C20). System schedules (without a person) never
    open a row.
    """

    if not team_id:
        return
    if not task.owner_person_id:
        # C01 / C27 / C32: team-maintenance roots have no change_requests row; end their
        # claims/notes/waits only when entering a terminal state (skip repeat terminal saves).
        if (
            not task.task.parent_task_id
            and task.state in REQUEST_TERMINAL_STATES
            and previous_state not in REQUEST_TERMINAL_STATES
        ):
            from storage import coordination_repository as _coord

            _coord.end_request_coordination_tx(
                conn,
                dialect,
                team_id=team_id,
                root_task_id=task.task.task_id,
                now=now,
            )
        return
    owner_person_id = str(task.owner_person_id)
    gateway = task.meta.gateway_context
    signed = gateway.task_context if gateway is not None else None
    schedule_run = gateway.schedule_run if gateway is not None else None
    if signed is not None and schedule_run is not None:
        raise IdentityRejected("A task cannot carry both an authority token and a scheduled run identity.")
    if signed is None and schedule_run is None:
        return
    is_child = bool(task.task.parent_task_id)
    # Normal delegated child tasks share their root's request_id and never own its lifecycle.
    # Child tasks that receive a fresh permit-backed ScheduleRunIdentityV1 (e.g. attach_owner_permit
    # in worker_interruption_escalation / sign_system_escalation, C30) admit and close their own row
    # when no other root task already owns that context_id.
    if is_child and schedule_run is None:
        return

    terminal = task.state in REQUEST_TERMINAL_STATES

    def _reuse_admitted(request_id: str, token_digest: str, *, verified_schedule_id: str | None = None) -> bool:
        existing = conn.execute(
            f"SELECT person_id, token_digest, root_task_id FROM change_requests WHERE team_id={dialect.bind} AND request_id={dialect.bind}",
            (team_id, request_id),
        ).fetchone()
        if existing is None:
            return False
        existing_root = str(existing[2] or "")
        # Delegated child sharing an already-admitted root's schedule_run: never mutate or close root's row.
        if is_child and existing_root and existing_root != task.task_id:
            return True
        if (
            str(existing[0]) == owner_person_id
            and str(existing[1] or "") == token_digest
        ):
            logger.debug(
                "Reusing admitted root request identity from change_requests for snapshot update. "
                "event=change_ledger_admitted_token_reused task_id=%s team_id=%s request_id=%s terminal=%s",
                task.task_id,
                team_id,
                request_id,
                terminal,
            )
            if terminal:
                state = RequestState.STOPPED if task.state is ProgressState.CANCELLED else RequestState.ENDED
                close_request(
                    conn, dialect, team_id=team_id, request_id=request_id,
                    person_id=owner_person_id, now=now, state=state, token_digest=token_digest,
                    root_task_id=task.task_id,
                )
                prune(conn, dialect, team_id=team_id, before=now - LEDGER_RETENTION)
            else:
                _sync_request_registry_metadata(
                    conn,
                    dialect,
                    team_id=team_id,
                    request_id=request_id,
                    task=task,
                    now=now,
                    verified_schedule_id=verified_schedule_id,
                )
            return True
        return False

    def _apply_verified(request_id: str, token_digest: str, *, verified_schedule_id: str | None = None) -> None:
        if terminal:
            state = RequestState.STOPPED if task.state is ProgressState.CANCELLED else RequestState.ENDED
            close_request(
                conn, dialect, team_id=team_id, request_id=request_id,
                person_id=owner_person_id, now=now, state=state, token_digest=token_digest,
                root_task_id=task.task_id,
            )
            prune(conn, dialect, team_id=team_id, before=now - LEDGER_RETENTION)
        else:
            open_request(
                conn, dialect, team_id=team_id, request_id=request_id,
                person_id=owner_person_id, now=now, token_digest=token_digest,
                root_task_id=task.task_id,
            )
            _sync_request_registry_metadata(
                conn,
                dialect,
                team_id=team_id,
                request_id=request_id,
                task=task,
                now=now,
                verified_schedule_id=verified_schedule_id,
            )

    if schedule_run is not None:
        run_request_id = str(schedule_run.context_id or "").strip()
        if not run_request_id:
            return
        permit_schedule_id = (
            str(schedule_run.permit.schedule_id)
            if schedule_run.permit.schedule_id is not MISSING
            else None
        )
        run_digest = schedule_run_token_digest(run_request_id, schedule_run.permit)
        if _reuse_admitted(run_request_id, run_digest, verified_schedule_id=permit_schedule_id):
            return
        port = AUTHORITY_VERIFIER_PORT.require()
        active_verifier = verifier or port.get_process_verifier() or port.default_verifier()
        try:
            verified_permit = active_verifier.verify_schedule_permit(
                schedule_run.permit,
                team_id=team_id,
                now=now,
                check_expiry=False,
                require_active_person=False,
            )
        except (IdentityRejected, ValueError) as exc:
            logger.warning(
                "Ignored unverified schedule run permit while saving a task. "
                "event=change_ledger_schedule_run_rejected task_id=%s team_id=%s error=%s",
                task.task_id, team_id, exc,
            )
            raise
        if verified_permit.person_id is None:
            return
        if verified_permit.person_id != task.owner_person_id:
            logger.warning(
                "Ignored schedule run permit that does not match the admitted task owner. "
                "event=change_ledger_task_owner_mismatch task_id=%s team_id=%s",
                task.task_id, team_id,
            )
            raise IdentityRejected("The schedule run identity does not match the task's admitted owner.")
        _apply_verified(
            run_request_id,
            run_digest,
            verified_schedule_id=verified_permit.schedule_id or permit_schedule_id,
        )
        return

    assert signed is not None
    if isinstance(signed.bound_to, AuthorityTokenBoundToRootTaskRecord) and (
        signed.person is MISSING or is_schedule_permit_binding(signed.bound_to.id)
    ):
        return
    signed_schedule_id = str(signed.schedule_id) if signed.schedule_id is not MISSING else None
    token_digest = sha256(signed.model_dump_json().encode("utf-8")).hexdigest()
    if isinstance(signed.bound_to, AuthorityTokenBoundToRootTaskRecord):
        if _reuse_admitted(signed.bound_to.request_id, token_digest, verified_schedule_id=signed_schedule_id):
            return
    port = AUTHORITY_VERIFIER_PORT.require()
    active_verifier = verifier or port.get_process_verifier() or port.default_verifier()
    try:
        verified = active_verifier.verify_historical_root_task(
            signed,
            team_id=team_id,
            now=now,
        )
    except IdentityRejected as exc:
        logger.warning(
            "Ignored unverified request identity while saving a task. "
            "event=change_ledger_task_identity_rejected task_id=%s team_id=%s code=%s",
            task.task_id, team_id, exc.code,
        )
        raise
    except ValueError:
        logger.warning(
            "Ignored unverified request identity while saving a task. "
            "event=change_ledger_task_identity_rejected task_id=%s team_id=%s",
            task.task_id, team_id,
        )
        raise
    if not (verified.is_gateway_issued or (verified.is_scheduler_issued and verified.schedule_id is not None)):
        return
    if verified.person_id != task.owner_person_id:
        logger.warning(
            "Ignored request identity that does not match the admitted task owner. "
            "event=change_ledger_task_owner_mismatch task_id=%s team_id=%s",
            task.task_id, team_id,
        )
        raise IdentityRejected("The request identity does not match the task's admitted owner.")
    _apply_verified(verified.request_id, token_digest, verified_schedule_id=verified.schedule_id or signed_schedule_id)


def require_same_request_identity(previous: TaskSnapshotRecord, current: TaskSnapshotRecord) -> None:
    """An admitted root (person request or person scheduled run) cannot lose or replace its identity.

    The previous snapshot is the trusted admission record. Removing its
    authority token or schedule run identity, changing its owner, or turning it
    into a child must abort the save rather than persisting a terminal task
    without closing its real request.
    """

    gateway = previous.meta.gateway_context
    if previous.task.parent_task_id or not previous.owner_person_id or gateway is None:
        return
    original = gateway.task_context
    original_schedule_run = gateway.schedule_run
    current_gateway = current.meta.gateway_context
    if original_schedule_run is not None:
        if (
            current.owner_person_id != previous.owner_person_id
            or current.task.parent_task_id
            or current_gateway is None
            or current_gateway.schedule_run != original_schedule_run
            or current_gateway.task_context is not None
        ):
            raise IdentityRejected("An admitted scheduled run task cannot change or remove its original identity.")
        return
    if original is None or original.person is MISSING:
        return
    bound_id = getattr(original.bound_to, "id", "")
    if isinstance(bound_id, str) and is_schedule_permit_binding(bound_id):
        return
    if (
        current.owner_person_id != previous.owner_person_id or current.task.parent_task_id
        or current_gateway is None or current_gateway.task_context != original
        or current_gateway.schedule_run is not None
    ):
        raise IdentityRejected("An admitted request task cannot change or remove its original signed identity.")


def _planned_digest_for(change: PlannedChange) -> str:
    """Compute the canonical digest for ``change`` using normalized values when provided."""

    values = change.planned_canonical if change.planned_canonical is not None else change.planned
    return planned_values_digest(_stored_fields(change), values)


def _version_shown_for(change: PlannedChange) -> str:
    """Field-scoped current-state digest for ``change`` (C02, C11, C16).

    Requires a non-empty ``change.current_version`` (C02 fail-closed). When a
    change targets specific fields and provides ``change.current``, binds only
    the current values of those fields so unrelated runtime upkeep (schedule
    advances, Objective task reviews) and the request's own disjoint field
    saves never void an approved ``use_change``, while any change (including
    system/unchecked writes) to the approved fields fails closed. Whole-record
    changes (``*``) use ``change.current_version`` verbatim.
    """

    base_version = str(change.current_version or "").strip()
    if not base_version:
        return ""
    fields = _stored_fields(change)
    if fields and ALL_FIELDS not in fields and change.current:
        scoped = {name: str(change.current.get(name, "")) for name in sorted(fields)}
        return planned_values_digest(fields, scoped)
    return base_version


def _consume_use_change_approval(
    conn: Any,
    dialect: SqlDialect,
    *,
    team_id: str,
    writer: ChangeWriter,
    change: PlannedChange,
    others: list[_CountedChange],
    now: datetime,
) -> bool:
    """Consume a single-use ``use_change`` decision if it is the newest person decision and version/digest match (C02, C09, C11, C16)."""

    lock = " FOR UPDATE" if dialect is POSTGRES else ""
    _set_lock_timeout(conn, dialect)
    p = dialect.bind
    record = change.record
    decided_states = sorted(PERSON_DECIDED_CASE_STATES)
    state_binds = ", ".join([p] * len(decided_states))
    row = conn.execute(
        f"""
        SELECT case_id, shown_position, version_shown, planned_fields, planned_digest, state, decision, used_at_utc
        FROM change_cases
        WHERE team_id={p} AND request_id={p} AND record_kind={p} AND record_key={p}
          AND state IN ({state_binds})
        ORDER BY decided_at_utc DESC, case_id DESC LIMIT 1{lock}
        """,
        (team_id, writer.request_id, record.kind.value, record.key, *decided_states),
    ).fetchone()
    if row is None:
        return False
    case_id = str(row[0])
    shown_position = int(row[1])
    version_shown = str(row[2] or "").strip()
    expected_fields = set(json.loads(str(row[3] or "[]")))
    expected_digest = str(row[4] or "").strip()
    latest_state = str(row[5] or "")
    latest_decision = str(row[6] or "")
    used_at = str(row[7] or "")
    if latest_state != CaseState.USED.value or latest_decision != "use_change" or used_at != "":
        return False
    latest_other_pos = others[-1].position if others else 0
    if latest_other_pos > shown_position:
        return False
    current_version = _version_shown_for(change)
    if not version_shown or not current_version:
        logger.warning(
            "Refused use_change approval because version_shown or current_version is empty. "
            "event=change_ledger_use_change_missing_version request_id=%s record_kind=%s record_key=%s case_id=%s",
            writer.request_id,
            record.kind.value,
            record.key,
            case_id,
        )
        return False
    version_ok = version_shown == current_version
    actual_fields = set(_stored_fields(change))
    actual_digest = _planned_digest_for(change)
    if not version_ok or actual_fields != expected_fields or actual_digest != expected_digest:
        logger.info(
            "Use-this-change approval did not match current version or planned values; left unused. "
            "event=change_ledger_use_change_mismatch request_id=%s record_kind=%s record_key=%s case_id=%s "
            "version_match=%s fields_match=%s digest_match=%s",
            writer.request_id,
            record.kind.value,
            record.key,
            case_id,
            version_ok,
            actual_fields == expected_fields,
            actual_digest == expected_digest,
        )
        return False
    at = now.isoformat()
    cursor = conn.execute(
        f"""
        UPDATE change_cases
        SET used_at_utc = {p}, updated_at_utc = {p}
        WHERE team_id = {p} AND case_id = {p} AND used_at_utc = ''
        """,
        (at, at, team_id, case_id),
    )
    consumed = int(getattr(cursor, "rowcount", 0) or 0) > 0
    if consumed:
        logger.info(
            "Consumed single-use use_change approval inside store write transaction. "
            "event=change_ledger_use_change_consumed request_id=%s record_kind=%s record_key=%s case_id=%s",
            writer.request_id,
            record.kind.value,
            record.key,
            case_id,
        )
    return consumed


def check_live_claim_for_change(
    conn: Any,
    dialect: SqlDialect,
    *,
    team_id: str,
    writer: ChangeWriter,
    change: PlannedChange,
    now: datetime,
) -> None:
    """Refuse a covered write with ``record_busy`` if another request holds a live claim (C01, C11, C15, F2).

    Runs for agent/system/scheduled writers (including ``SYSTEM`` and ``checked=False``) and every
    change type (including ``CREATE`` and ``APPEND``). Exempts ``ChangeWriterKind.PERSON`` so a
    person's own direct controls (e.g. Objective pause/stop/resume/abandon/delete) are never
    blocked by advisory agent claims. Returns immediately when coordination tables are absent
    and never imports heavy wire modules while holding a database write lock (C15). Never raises on
    unmappable keys: logs ``event=shared_work_key_unmappable`` and skips only the claim check.
    """

    if not team_id or writer.kind is ChangeWriterKind.PERSON:
        return
    from storage import coordination_repository as _coord

    if not _coord.coordination_tables_present(conn, dialect):
        return

    key_pair: tuple[str, str] | None = change.coordination_key
    if key_pair is None:
        key_pair = _coord.record_ref_to_resource_key(change.record.kind, change.record.key)
        if key_pair is None:
            if change.record.kind in {ChangeRecordKind.KNOWLEDGE_PAGE, ChangeRecordKind.MEMORY_FACT}:
                logger.debug(
                    "Skipping claim check for %s write without explicit coordination_key. "
                    "event=shared_work_key_unmappable record_kind=%s record_key=%s",
                    change.record.kind.value,
                    change.record.kind.value,
                    change.record.key,
                )
            else:
                logger.warning(
                    "Could not map covered record to a coordination resource_key; skipping claim check. "
                    "event=shared_work_key_unmappable record_kind=%s record_key=%s",
                    change.record.kind.value,
                    change.record.key,
                )
            return

    raw_key, raw_scope = key_pair
    validated = _coord.safe_validate_resource_key(raw_key)
    if validated is None:
        logger.warning(
            "Covered record coordination key is outside the contract grammar; skipping claim check. "
            "event=shared_work_key_unmappable record_kind=%s record_key=%s candidate=%s",
            change.record.kind.value,
            change.record.key,
            raw_key,
        )
        return
    scope = str(raw_scope or "")
    if _coord.is_person_space_key(validated) and not scope:
        logger.warning(
            "Person-space coordination key missing owner scope; skipping claim check. "
            "event=shared_work_key_unmappable record_kind=%s record_key=%s candidate=%s",
            change.record.kind.value,
            change.record.key,
            validated,
        )
        return
    busy = _coord.check_live_claim_conflict(
        conn,
        dialect,
        team_id=team_id,
        resource_key=validated,
        person_scope=scope,
        writer_request_id=writer.effective_coordination_id,
        writer_person_id=writer.person_id,
        now=now,
    )
    if busy is not None:
        retry_at = _coord.format_wire_timestamp(busy.ends_at_utc)
        claim_block = {
            "claim_id": busy.claim_id,
            "resource": busy.resource,
            "ends_at": retry_at,
            "whose": busy.whose,
            "notes_total": busy.notes_total,
        }
        raise ChangeRefused(
            ChangeRefusal.RECORD_BUSY,
            f"Another request currently holds a claim on {busy.resource} until {retry_at}.",
            details={"retry_at": retry_at, "claim": claim_block},
        )


def check_change(
    conn: Any,
    dialect: SqlDialect,
    *,
    team_id: str,
    writer: ChangeWriter,
    change: PlannedChange,
    now: datetime,
    skip_conflict: bool = False,
) -> None:
    """Raise ``ChangeRefused`` when a person's request may not make this change (module docstring).

    ``skip_conflict=True`` is reserved for pure disable/turn-off operations
    (§7.10: turning something off never waits, while closed requests are still refused).
    """

    # C01: Live claim checks run BEFORE writer-kind, checked=False, and change_type early returns.
    check_live_claim_for_change(conn, dialect, team_id=team_id, writer=writer, change=change, now=now)
    if writer.kind not in {ChangeWriterKind.REQUEST, ChangeWriterKind.SCHEDULED} or not writer.checked:
        return
    if writer.kind is ChangeWriterKind.SCHEDULED and not writer.request_id:
        logger.warning(
            "Refused checked scheduled write without a verified work_id (R3 C01). "
            "event=change_ledger_scheduled_missing_work_id team_id=%s record_kind=%s record_key=%s",
            team_id,
            change.record.kind.value,
            change.record.key,
        )
        raise _closed(writer, change.record, RequestState.ENDED)
    record = change.record
    start, state = _request_row(conn, dialect, team_id=team_id, writer=writer)
    if state is not RequestState.OPEN:
        raise _closed(writer, record, state)
    if skip_conflict or change.change_type is ChangeType.CREATE:
        return
    if change.change_type is ChangeType.APPEND:
        if not change.fields:
            return
        all_others = _counted_changes(conn, dialect, team_id=team_id, writer=writer, record=record, after=start)
        # Field-scoped APPEND (e.g. Objective measurement point append or new series)
        # skips conflict checks against unrelated writes and sibling appends, but MUST
        # NOT skip conflict/escalation checks when a counted CHANGE after request start
        # overlaps its fields (e.g. series removal or unit/target change, F4).
        others = [
            counted
            for counted in all_others
            if counted.change_type is ChangeType.CHANGE and bool(_overlapping_fields(change.fields, [counted]))
        ]
        if not others:
            return
    else:
        all_others = _counted_changes(conn, dialect, team_id=team_id, writer=writer, record=record, after=start)
        # Field-scoped APPEND rows (e.g. Objective measurement point appends) never conflict
        # with unrelated CHANGE writes, but do count against a CHANGE that overlaps their fields
        # (such as overwriting that date, removing the series, or changing its metadata).
        others = [
            counted
            for counted in all_others
            if counted.change_type is not ChangeType.APPEND or bool(_overlapping_fields(change.fields, [counted]))
        ]
    if _consume_use_change_approval(
        conn, dialect, team_id=team_id, writer=writer, change=change, others=others, now=now
    ):
        return
    until = _escalated_until(conn, dialect, team_id=team_id, record=record, now=now)
    if until is not None:
        shown_pos = others[-1].position if others else current_position(conn, dialect, team_id)
        active = _current_active_case(conn, dialect, team_id=team_id, writer=writer, record=record)
        if active is not None and active[1] is CaseState.ASKED:
            raise _already_asked(writer, change, others=others, case_id=active[0], escalated_until=until)
        if active is not None:
            case_id, opened_by = active[0], OPENED_BY_CONFLICT
        else:
            count = _case_count_for(conn, dialect, team_id=team_id, writer=writer, record=record)
            case_id = _new_case_id(team_id, writer, record, shown_pos, case_count=count, tag=OPENED_BY_ESCALATION)
            opened_by = OPENED_BY_ESCALATION
        raise _escalated(
            team_id,
            writer,
            change,
            until,
            others=others,
            shown_position=shown_pos,
            case_id=case_id,
            opened_by=opened_by,
            now=now,
        )
    if others:
        seen = max(start, _reviewed_position(conn, dialect, team_id=team_id, writer=writer, record=record))
        unseen = [counted for counted in others if counted.position > seen]
        if unseen:
            case_id = _new_case_id(team_id, writer, record, unseen[-1].position)
            raise _not_yet_seen(team_id, writer, change, others=others, unseen=unseen, case_id=case_id, now=now)
    overlap = _overlapping_fields(change.fields, others)
    if overlap:
        shown_pos = others[-1].position if others else current_position(conn, dialect, team_id)
        active = _current_active_case(conn, dialect, team_id=team_id, writer=writer, record=record)
        if active is not None and active[1] is CaseState.ASKED:
            raise _already_asked(writer, change, others=others, case_id=active[0])
        if active is not None:
            case_id, opened_by = active[0], OPENED_BY_CONFLICT
        else:
            count = _case_count_for(conn, dialect, team_id=team_id, writer=writer, record=record)
            case_id = _new_case_id(team_id, writer, record, shown_pos, case_count=count, tag=OPENED_BY_OVERLAP)
            opened_by = OPENED_BY_OVERLAP
        raise _needs_person(
            team_id,
            writer,
            change,
            others=others,
            overlap=overlap,
            shown_position=shown_pos,
            case_id=case_id,
            opened_by=opened_by,
            now=now,
        )


def _sanitized_record_label(label: str) -> str:
    """Single-line, sensitive-content-checked, bounded label stored for R1d notices."""

    cleaned = " ".join(str(label or "").split()).strip()
    if not cleaned:
        return ""
    if _SENSITIVE_CONTENT.scan(cleaned).is_blocked:
        return ""
    return cleaned[:RECORD_LABEL_LIMIT]


def record_change(
    conn: Any,
    dialect: SqlDialect,
    *,
    team_id: str,
    writer: ChangeWriter,
    change: PlannedChange,
    version: str,
    now: datetime,
) -> int:
    """Record one change after the store wrote it, in the same transaction; returns its position."""

    position = _next_position(conn, dialect, team_id)
    record = change.record
    p = dialect.bind
    conn.execute(
        f"""
        INSERT INTO change_ledger (
            team_id, position, record_kind, record_key, change_type, writer_kind,
            request_id, person_id, version, checked, changed_at_utc, changed_fields, record_label
        ) VALUES ({', '.join([p] * 13)})
        """,
        (
            team_id,
            position,
            record.kind.value,
            record.key,
            change.change_type.value,
            writer.kind.value,
            writer.request_id,
            writer.person_id,
            version,
            1 if writer.checked else 0,
            now.isoformat(),
            json.dumps(_stored_fields(change)),
            _sanitized_record_label(_record_label(change)),
        ),
    )
    logger.debug(
        "Recorded a change. event=change_ledger_recorded position=%s record_kind=%s record_key=%s change_type=%s "
        "writer_kind=%s request_id=%s",
        position,
        record.kind.value,
        record.key,
        change.change_type.value,
        writer.kind.value,
        writer.request_id,
    )
    return position


def save_review(conn: Any, dialect: SqlDialect, review: PendingReview) -> None:
    """Save what a refused request was shown, in the store's own new transaction (the caller commits).

    The refused write rolled back, so this cannot share its transaction. A
    review only moves forward: a slower save never hides a newer change.
    Open cases refresh their latest planned values/digest/brief on retry
    (never mutating a case once asked or decided, C03).
    """

    p = dialect.bind
    at = review.at.isoformat()
    record = review.record
    conn.execute(
        f"""
        INSERT INTO change_reviews (
            team_id, request_id, record_kind, record_key, person_id,
            reviewed_position, noticed_position, updated_at_utc
        ) VALUES ({p}, {p}, {p}, {p}, {p}, {p}, {p}, {p})
        ON CONFLICT (team_id, request_id, record_kind, record_key) DO UPDATE SET
            reviewed_position = CASE
                WHEN excluded.reviewed_position > change_reviews.reviewed_position
                THEN excluded.reviewed_position ELSE change_reviews.reviewed_position END,
            noticed_position = CASE
                WHEN excluded.noticed_position > change_reviews.noticed_position
                THEN excluded.noticed_position ELSE change_reviews.noticed_position END,
            updated_at_utc = excluded.updated_at_utc
        """,
        (
            review.team_id,
            review.request_id,
            record.kind.value,
            record.key,
            review.person_id,
            review.shown_position,
            review.shown_position,
            at,
        ),
    )
    planned_fields_json = json.dumps(sorted(review.planned_fields))
    conn.execute(
        f"""
        INSERT INTO change_cases (
            team_id, request_id, record_kind, record_key, case_id, shown_position,
            person_id, state, opened_at_utc, updated_at_utc,
            version_shown, planned_fields, planned_digest, record_label, brief_json, opened_by
        ) VALUES ({', '.join([p] * 16)})
        ON CONFLICT (team_id, case_id) DO UPDATE SET
            shown_position = CASE
                WHEN excluded.shown_position > change_cases.shown_position
                THEN excluded.shown_position ELSE change_cases.shown_position END,
            version_shown = excluded.version_shown,
            planned_fields = excluded.planned_fields,
            planned_digest = excluded.planned_digest,
            record_label = CASE
                WHEN excluded.record_label <> '' THEN excluded.record_label ELSE change_cases.record_label END,
            brief_json = CASE
                WHEN excluded.brief_json <> '' THEN excluded.brief_json ELSE change_cases.brief_json END,
            updated_at_utc = excluded.updated_at_utc
        WHERE change_cases.state = {p}
        """,
        (
            review.team_id,
            review.request_id,
            record.kind.value,
            record.key,
            review.case_id,
            review.shown_position,
            review.person_id,
            CaseState.OPEN.value,
            at,
            at,
            review.version_shown,
            planned_fields_json,
            review.planned_digest,
            _sanitized_record_label(review.record_label),
            review.brief_json,
            review.opened_by or OPENED_BY_CONFLICT,
            CaseState.OPEN.value,
        ),
    )
    logger.info(
        "Saved what a request was shown about another writer's change. event=change_ledger_review_saved "
        "request_id=%s record_kind=%s record_key=%s case_id=%s shown_position=%s",
        review.request_id, record.kind.value, record.key, review.case_id, review.shown_position,
    )


def prune(conn: Any, dialect: SqlDialect, *, team_id: str, before: datetime) -> None:
    """Delete ledger entries, reviews, cases and closed request rows older than ``before`` (``LEDGER_RETENTION``)."""

    p = dialect.bind
    if dialect is POSTGRES:
        # A terminal save already holds its own request row. Never wait for
        # another save's row while pruning: two closures could otherwise each
        # delete the other's old row and deadlock. Busy rows remain for a later
        # cleanup; retention is independent of lifecycle correctness.
        conn.execute(
            f"DELETE FROM change_ledger WHERE (team_id, position) IN "
            f"(SELECT team_id, position FROM change_ledger WHERE team_id={p} AND changed_at_utc < {p} "
            "FOR UPDATE SKIP LOCKED)", (team_id, before.isoformat()),
        )
        conn.execute(
            f"DELETE FROM change_requests WHERE (team_id, request_id) IN "
            f"(SELECT team_id, request_id FROM change_requests WHERE team_id={p} AND state <> {p} "
            f"AND closed_at_utc < {p} FOR UPDATE SKIP LOCKED)",
            (team_id, RequestState.OPEN.value, before.isoformat()),
        )
        for table in (CHANGE_REVIEWS_TABLE, CHANGE_CASES_TABLE):
            # A record can have several cases: pruning one old case must not
            # remove its newer ones. Reviews still have one row per request/record.
            keys = "team_id, case_id" if table == CHANGE_CASES_TABLE else "team_id, request_id, record_kind, record_key"
            conn.execute(
                f"DELETE FROM {table} WHERE ({keys}) IN "
                f"(SELECT {keys} FROM {table} "
                f"WHERE team_id={p} AND updated_at_utc < {p} FOR UPDATE SKIP LOCKED)",
                (team_id, before.isoformat()),
            )
        return
    conn.execute(f"DELETE FROM change_ledger WHERE team_id={p} AND changed_at_utc < {p}", (team_id, before.isoformat()))
    conn.execute(
        f"DELETE FROM change_requests WHERE team_id={p} AND state <> {p} AND closed_at_utc < {p}",
        (team_id, RequestState.OPEN.value, before.isoformat()),
    )
    for table in (CHANGE_REVIEWS_TABLE, CHANGE_CASES_TABLE):
        conn.execute(f"DELETE FROM {table} WHERE team_id={p} AND updated_at_utc < {p}", (team_id, before.isoformat()))


class ChangeRequestStore:
    """Opens and closes request rows in their own short transaction (the team lead's admission and task end)."""

    def __init__(self, settings: StorageSettings) -> None:
        if settings.backend == STORAGE_BACKEND_SQLITE and settings.sqlite_path:
            self._dialect, self._target = SQLITE, settings.sqlite_path
        elif settings.backend == STORAGE_BACKEND_POSTGRES and settings.postgres_dsn:
            self._dialect, self._target = POSTGRES, settings.postgres_dsn
        else:
            raise NotImplementedError(f"The change ledger has no storage for backend {settings.backend!r}.")
        if repositories_are_read_only():
            return
        if self._dialect is SQLITE:
            ensure_storage_parent_dir(self._target)
        with self._connect() as conn:
            conn.begin_write()
            ensure_ledger_tables(conn, self._dialect)
            conn.commit()

    def _connect(self) -> Any:
        return connect_sqlite(self._target) if self._dialect is SQLITE else connect_postgres(self._target)

    def open(
        self, *, team_id: str, request_id: str, person_id: str, now: datetime, root_task_id: str = ""
    ) -> int:
        with self._connect() as conn:
            conn.begin_write()
            start = open_request(
                conn,
                self._dialect,
                team_id=team_id,
                request_id=request_id,
                person_id=person_id,
                now=now,
                root_task_id=root_task_id,
            )
            conn.commit()
        return start

    def close(self, *, team_id: str, request_id: str, person_id: str, state: RequestState, now: datetime) -> None:
        with self._connect() as conn:
            conn.begin_write()
            close_request(
                conn, self._dialect, team_id=team_id, request_id=request_id, person_id=person_id, state=state, now=now
            )
            prune(conn, self._dialect, team_id=team_id, before=now - LEDGER_RETENTION)
            conn.commit()


def _next_position(conn: Any, dialect: SqlDialect, team_id: str) -> int:
    _set_lock_timeout(conn, dialect)
    p = dialect.bind
    row = conn.execute(
        f"""
        INSERT INTO change_ledger_positions (team_id, position) VALUES ({p}, 1)
        ON CONFLICT (team_id) DO UPDATE SET position = change_ledger_positions.position + 1
        RETURNING position
        """,
        (team_id,),
    ).fetchone()
    return int(row[0])


def _set_lock_timeout(conn: Any, dialect: SqlDialect) -> None:
    if dialect is POSTGRES:
        # SET cannot take a bind parameter; the value is a constant.
        conn.execute(f"SET LOCAL lock_timeout = '{int(LEDGER_LOCK_TIMEOUT_MS)}ms'")


def _request_row(
    conn: Any, dialect: SqlDialect, *, team_id: str, writer: ChangeWriter
) -> tuple[int, RequestState]:
    # Lock before checking, held until the store's write commits. Request
    # closure updates this same row and cannot commit in the middle of a write.
    # SQLite's BEGIN IMMEDIATE already provides the corresponding exclusion.
    lock = " FOR UPDATE" if dialect is POSTGRES else ""
    _set_lock_timeout(conn, dialect)
    p = dialect.bind
    row = conn.execute(
        f"SELECT start_position, state FROM change_requests WHERE team_id={p} AND request_id={p}{lock}",
        (team_id, writer.request_id),
    ).fetchone()
    if row is not None:
        return int(row[0]), RequestState(str(row[1]))
    logger.warning(
        "Refused a change from a request with no durable admission. "
        "event=change_ledger_request_not_admitted request_id=%s", writer.request_id,
    )
    raise ChangeRefused(
        ChangeRefusal.REQUEST_CLOSED,
        "This request has no recorded admission, so its change was not made. Repeat the request in a new message.",
        {"request_state": "not_admitted"},
    )


# -- reading what counts against a request --------------------------------------------


def _counted_changes(
    conn: Any, dialect: SqlDialect, *, team_id: str, writer: ChangeWriter, record: RecordRef, after: int
) -> list[_CountedChange]:
    """Changes to the record after ``after`` that may count against this request, oldest first.

    Excludes fieldless ``APPEND`` rows (knowledge notes) and upgraded 0.9 ``APPEND`` rows
    carrying ``OLDER_ENTRY_FIELDS`` (``["*"]``); field-scoped ``APPEND`` rows are returned
    with ``change_type=ChangeType.APPEND`` so ``check_change`` counts them only against an
    overlapping ``CHANGE``.
    """

    p = dialect.bind
    writers = ", ".join([p] * len(COUNTED_WRITERS))
    rows = conn.execute(
        f"""
        SELECT position, writer_kind, person_id, changed_fields, changed_at_utc, change_type FROM change_ledger
        WHERE team_id={p} AND record_kind={p} AND record_key={p} AND position > {p}
          AND writer_kind IN ({writers}) AND request_id <> {p}
          AND (change_type <> {p} OR (changed_fields <> '[]' AND changed_fields <> {p})) AND checked = 1
        ORDER BY position
        """,
        (
            team_id,
            record.kind.value,
            record.key,
            after,
            *(kind.value for kind in COUNTED_WRITERS),
            writer.request_id,
            ChangeType.APPEND.value,
            OLDER_ENTRY_FIELDS,
        ),
    ).fetchall()
    return [
        _CountedChange(
            position=int(row[0]),
            writer_kind=ChangeWriterKind(str(row[1])),
            person_id=str(row[2]),
            fields=frozenset(json.loads(str(row[3]))),
            changed_at=str(row[4]),
            change_type=ChangeType(str(row[5])),
        )
        for row in rows
    ]


def _reviewed_position(conn: Any, dialect: SqlDialect, *, team_id: str, writer: ChangeWriter, record: RecordRef) -> int:
    p = dialect.bind
    row = conn.execute(
        f"""
        SELECT reviewed_position FROM change_reviews
        WHERE team_id={p} AND request_id={p} AND record_kind={p} AND record_key={p}
        """,
        (team_id, writer.request_id, record.kind.value, record.key),
    ).fetchone()
    return int(row[0]) if row is not None else 0


def _current_active_case(
    conn: Any, dialect: SqlDialect, *, team_id: str, writer: ChangeWriter, record: RecordRef
) -> tuple[str, CaseState] | None:
    """Return the single active ``(case_id, state)`` in ``open`` or ``asked`` for ``(request, record)`` (C09)."""

    p = dialect.bind
    row = conn.execute(
        f"""
        SELECT case_id, state FROM change_cases
        WHERE team_id={p} AND request_id={p} AND record_kind={p} AND record_key={p}
          AND state IN ({p}, {p})
        ORDER BY shown_position DESC, opened_at_utc DESC, case_id DESC LIMIT 1
        """,
        (team_id, writer.request_id, record.kind.value, record.key, CaseState.OPEN.value, CaseState.ASKED.value),
    ).fetchone()
    if row is None:
        return None
    return str(row[0]), CaseState(str(row[1]))


def _case_count_for(
    conn: Any, dialect: SqlDialect, *, team_id: str, writer: ChangeWriter, record: RecordRef
) -> int:
    """How many cases have been stored for ``(request, record)``; monotonic under the store write lock (C09)."""

    p = dialect.bind
    row = conn.execute(
        f"""
        SELECT COUNT(*) FROM change_cases
        WHERE team_id={p} AND request_id={p} AND record_kind={p} AND record_key={p}
        """,
        (team_id, writer.request_id, record.kind.value, record.key),
    ).fetchone()
    return int(row[0]) if row is not None else 0


def _new_case_id(
    team_id: str,
    writer: ChangeWriter,
    record: RecordRef,
    shown_position: int,
    *,
    case_count: int | None = None,
    tag: str = "",
) -> str:
    """A new ledger position (or post-decision follow-up keyed by monotonic ``case_count``) gets a unique case id."""

    parts: list[Any] = [team_id, writer.request_id, record.kind.value, record.key, shown_position]
    if case_count is not None or tag:
        parts.extend([case_count, tag])
    identity = json.dumps(parts)
    return f"case_{sha256(identity.encode()).hexdigest()[:16]}"


def _escalated_until(
    conn: Any, dialect: SqlDialect, *, team_id: str, record: RecordRef, now: datetime
) -> datetime | None:
    """When escalation of this record ends, or None when it is not escalated.

    Counts only primary conflict cases (``opened_by='conflict'``) opened after
    both the sliding ``ESCALATION_WINDOW`` and the latest real person decision
    (``kept``, ``used``, or ``stopped``) on this record (C04).
    """

    p = dialect.bind
    decided_states = sorted(PERSON_DECIDED_CASE_STATES)
    state_binds = ", ".join([p] * len(decided_states))
    latest_decided_row = conn.execute(
        f"""
        SELECT MAX(decided_at_utc) FROM change_cases
        WHERE team_id={p} AND record_kind={p} AND record_key={p}
          AND state IN ({state_binds}) AND decided_at_utc <> ''
        """,
        (team_id, record.kind.value, record.key, *decided_states),
    ).fetchone()
    window_floor = (now - ESCALATION_WINDOW).isoformat()
    latest_decided = str(latest_decided_row[0] or "") if latest_decided_row is not None else ""
    cutoff = max(window_floor, latest_decided)
    rows = conn.execute(
        f"""
        SELECT opened_at_utc FROM change_cases
        WHERE team_id={p} AND record_kind={p} AND record_key={p}
          AND opened_by={p} AND opened_at_utc > {p}
        ORDER BY opened_at_utc DESC LIMIT {int(ESCALATION_CASES)}
        """,
        (team_id, record.kind.value, record.key, OPENED_BY_CONFLICT, cutoff),
    ).fetchall()
    if len(rows) < ESCALATION_CASES:
        return None
    # It lasts until the oldest of the latest conflicts leaves the window.
    return datetime.fromisoformat(str(rows[-1][0])) + ESCALATION_WINDOW


def unnoticed_changes(
    conn: Any,
    dialect: SqlDialect,
    *,
    team_id: str,
    request_id: str,
    person_id: str,
    limit: int = 8,
) -> list[UnnoticedChange]:
    """Records this request changed or saw a brief for that another counted writer changed after ``noticed_position``.

    Runs as a single indexed SQL query (C07, C14) on both SQLite and PostgreSQL.
    """

    if not team_id or not request_id or limit <= 0:
        return []
    p = dialect.bind
    req_row = conn.execute(
        f"SELECT start_position, state FROM change_requests WHERE team_id={p} AND request_id={p}",
        (team_id, request_id),
    ).fetchone()
    if req_row is None or str(req_row[1]) != RequestState.OPEN.value:
        return []
    start_pos = int(req_row[0])
    writers = ", ".join([p] * len(COUNTED_WRITERS))
    writer_values = tuple(kind.value for kind in COUNTED_WRITERS)
    floor_fn = "GREATEST" if dialect is POSTGRES else "MAX"
    rows = conn.execute(
        f"""
        WITH touched AS (
            SELECT record_kind, record_key FROM change_ledger
            WHERE team_id={p} AND request_id={p}
            UNION
            SELECT record_kind, record_key FROM change_reviews
            WHERE team_id={p} AND request_id={p}
        ),
        ranked AS (
            SELECT
                l.record_kind,
                l.record_key,
                l.position,
                l.writer_kind,
                l.person_id,
                l.changed_fields,
                l.changed_at_utc,
                l.record_label,
                ROW_NUMBER() OVER (
                    PARTITION BY l.record_kind, l.record_key ORDER BY l.position DESC
                ) AS rn
            FROM touched t
            JOIN change_ledger l
              ON l.team_id={p}
             AND l.record_kind=t.record_kind
             AND l.record_key=t.record_key
            LEFT JOIN change_reviews r
              ON r.team_id={p}
             AND r.request_id={p}
             AND r.record_kind=t.record_kind
             AND r.record_key=t.record_key
            WHERE l.position > {floor_fn}({p}, COALESCE(r.reviewed_position, 0), COALESCE(r.noticed_position, 0))
              AND l.writer_kind IN ({writers})
              AND l.request_id <> {p}
              AND (l.change_type <> {p} OR (l.changed_fields <> '[]' AND l.changed_fields <> {p}))
              AND l.checked = 1
        )
        SELECT record_kind, record_key, position, writer_kind, person_id,
               changed_fields, changed_at_utc, record_label
        FROM ranked
        WHERE rn = 1
        ORDER BY position DESC
        LIMIT {int(limit)}
        """,
        (
            team_id,
            request_id,
            team_id,
            request_id,
            team_id,
            team_id,
            request_id,
            start_pos,
            *writer_values,
            request_id,
            ChangeType.APPEND.value,
            OLDER_ENTRY_FIELDS,
        ),
    ).fetchall()
    results: list[UnnoticedChange] = []
    for row in rows:
        rec_kind_str = str(row[0])
        rec_key = str(row[1])
        w_kind = ChangeWriterKind(str(row[3]))
        same_person = bool(person_id) and str(row[4]) == person_id
        label = str(row[7] or "").strip() or rec_key
        results.append(
            UnnoticedChange(
                record=RecordRef(ChangeRecordKind(rec_kind_str), rec_key),
                record_label=label,
                latest_position=int(row[2]),
                writer_kind=w_kind,
                writer_label=_WRITER_LABELS[(w_kind, same_person)],
                changed_at_utc=str(row[6]),
                fields=tuple(sorted(json.loads(str(row[5])))),
            )
        )
    return results


def advance_noticed_positions(
    conn: Any,
    dialect: SqlDialect,
    *,
    team_id: str,
    request_id: str,
    person_id: str,
    positions: Mapping[RecordRef, int],
    now: datetime,
) -> None:
    """Move ``change_reviews.noticed_position`` forward without altering ``reviewed_position`` (R1d)."""

    if not positions:
        return
    p = dialect.bind
    at = now.isoformat()
    for record, position in positions.items():
        conn.execute(
            f"""
            INSERT INTO change_reviews (
                team_id, request_id, record_kind, record_key, person_id,
                reviewed_position, noticed_position, updated_at_utc
            ) VALUES ({p}, {p}, {p}, {p}, {p}, 0, {p}, {p})
            ON CONFLICT (team_id, request_id, record_kind, record_key) DO UPDATE SET
                noticed_position = CASE
                    WHEN excluded.noticed_position > change_reviews.noticed_position
                    THEN excluded.noticed_position ELSE change_reviews.noticed_position END,
                updated_at_utc = excluded.updated_at_utc
            """,
            (team_id, request_id, record.kind.value, record.key, person_id, int(position), at),
        )


# Shared field-key prefixes for per-entry Objective tracking ledger keys (C03, C26, F2, C48).
MEASUREMENT_FIELD_PREFIX = "measurements:"
MEASUREMENT_NAME_FIELD_PREFIX = "measurement_names:"
PROPOSAL_FIELD_PREFIX = "proposals:"
PLAN_STEP_FIELD_PREFIX = "plan_steps:"


def measurement_name_field_key(name: str) -> str:
    """Ledger field key for a measurement's normalized name so removal and by-name re-creation overlap (F4, C48)."""

    normalized = " ".join(str(name or "").strip().lower().split())
    return f"{MEASUREMENT_NAME_FIELD_PREFIX}{normalized}"


def split_measurement_point_field_key(field_key: str) -> tuple[str, str] | None:
    """Return ``(series_key, point_date)`` when ``field_key`` is ``measurements:<id>:<YYYY-MM-DD>``, else None.

    Record IDs may themselves contain colons (for example ``lat`` and ``lat:p95``), so only a
    valid trailing ISO calendar date under ``measurements:`` defines a parent/child scope (C21, C26).
    """

    if not field_key.startswith(MEASUREMENT_FIELD_PREFIX):
        return None
    parent, sep, suffix = field_key.rpartition(":")
    if not sep or parent == MEASUREMENT_FIELD_PREFIX[:-1] or not CALENDAR_DATE_PATTERN.match(suffix):
        return None
    try:
        date.fromisoformat(suffix)
    except ValueError:
        return None
    return parent, suffix


def _measurement_point_parent(field_key: str) -> str | None:
    parsed = split_measurement_point_field_key(field_key)
    return parsed[0] if parsed is not None else None


def _field_overlaps(left: str, right: str) -> bool:
    """True when two ledger field keys refer to the same field or a measurement series/point parent-child pair."""

    if left == right or left == ALL_FIELDS or right == ALL_FIELDS:
        return True
    return _measurement_point_parent(right) == left or _measurement_point_parent(left) == right


def _overlapping_fields(planned: frozenset[str], others: list[_CountedChange]) -> frozenset[str]:
    """The fields both this change and the counted changes set (``ALL_FIELDS`` and parent scopes overlap children)."""

    other_fields: frozenset[str] = frozenset().union(*(counted.fields for counted in others))
    if not planned or not other_fields:
        return frozenset()
    if ALL_FIELDS in planned:
        return other_fields
    if ALL_FIELDS in other_fields:
        return planned
    return frozenset(
        name for name in planned if any(_field_overlaps(name, other) for other in other_fields)
    )


def _stored_fields(change: PlannedChange) -> list[str]:
    if change.change_type is ChangeType.CREATE:
        return [ALL_FIELDS]
    return sorted(change.fields)


# -- refusals and their briefs ----------------------------------------------------------

_SENSITIVE_CONTENT = SensitiveContentRules()


def _shown_value(text: str) -> str:
    """A value as a brief shows it: hidden when it looks like a credential, cut when long."""

    if _SENSITIVE_CONTENT.scan(text).is_blocked:
        return _HIDDEN_VALUE
    if len(text) <= BRIEF_VALUE_LIMIT:
        return text
    return text[:BRIEF_VALUE_LIMIT] + _SHORTENED_VALUE


def _writer_label(writer: ChangeWriter, counted: _CountedChange) -> str:
    same_person = bool(writer.person_id) and counted.person_id == writer.person_id
    return _WRITER_LABELS[(counted.writer_kind, same_person)]


def _fields_text(fields: frozenset[str]) -> str:
    return "the whole record" if ALL_FIELDS in fields else ", ".join(sorted(fields))


def _record_label(change: PlannedChange) -> str:
    return change.label or change.record.key


def _lookup_current_value(current: Mapping[str, str], name: str) -> str | None:
    """Look up ``name`` in ``current``, falling back to its measurement series key when ``name`` is a point key."""

    if name in current:
        return current[name]
    parent = _measurement_point_parent(name)
    if parent is not None and parent in current:
        return current[parent]
    return None


def _brief(writer: ChangeWriter, change: PlannedChange, shown: list[_CountedChange], case_id: str) -> dict[str, Any]:
    """What a refused request is shown: who changed which fields, the values now, and its own plan."""

    fields: frozenset[str] = frozenset().union(*(counted.fields for counted in shown))
    names = sorted(change.current) if ALL_FIELDS in fields else sorted(fields)
    listed = shown[-BRIEF_CHANGES_LIMIT:]
    now_values: dict[str, str] = {}
    for name in names:
        resolved = _lookup_current_value(change.current, name)
        if resolved is not None:
            now_values[name] = _shown_value(resolved)
    return {
        "record": _record_label(change),
        "case_id": case_id,
        "changes": [
            {
                "by": _writer_label(writer, counted),
                "at": counted.changed_at,
                "fields": sorted(counted.fields),
            }
            for counted in listed
        ],
        "earlier_changes_not_listed": len(shown) - len(listed),
        "now": now_values,
        "you_planned": {name: _shown_value(value) for name, value in sorted(change.planned.items())},
    }


def _changes_text(writer: ChangeWriter, shown: list[_CountedChange]) -> str:
    latest = shown[-1]
    text = f"{_writer_label(writer, latest)} changed {_fields_text(latest.fields)} at {latest.changed_at}"
    return text if len(shown) == 1 else f"{len(shown)} changes, the latest: {text}"


def _person_decides_text(overlap: frozenset[str], *, case_id: str = "") -> str:
    ask_hint = (
        f"or ask the person with ask_about_change(case_id={case_id!r}, question=...)"
        if case_id
        else "or ask the person with ask_about_change"
    )
    return (
        f"It set {_fields_text(overlap)}, which your change sets too, and only the person can decide which to keep. "
        f"Leave the record as it is, read it again and save a change to other fields only, {ask_hint}."
    )


def _pending_review_for(
    team_id: str,
    writer: ChangeWriter,
    change: PlannedChange,
    *,
    shown_position: int,
    case_id: str,
    brief: Mapping[str, Any],
    opened_by: str,
    now: datetime,
) -> PendingReview:
    return PendingReview(
        team_id=team_id,
        request_id=writer.request_id,
        person_id=writer.person_id,
        record=change.record,
        shown_position=shown_position,
        case_id=case_id,
        at=now,
        version_shown=_version_shown_for(change),
        planned_fields=tuple(_stored_fields(change)),
        planned_digest=_planned_digest_for(change),
        record_label=_record_label(change),
        brief_json=json.dumps(brief, sort_keys=True, separators=(",", ":"), ensure_ascii=False),
        opened_by=opened_by,
    )


def _closed(writer: ChangeWriter, record: RecordRef, state: RequestState) -> ChangeRefused:
    logger.info(
        "Refused a change from a request that is no longer running. event=change_ledger_request_closed "
        "request_id=%s state=%s record_kind=%s record_key=%s",
        writer.request_id,
        state.value,
        record.kind.value,
        record.key,
    )
    return ChangeRefused(
        ChangeRefusal.REQUEST_CLOSED,
        f"This request was {state.value}, so it no longer changes anything. Nothing was changed.",
        {"request_state": state.value},
    )


def _not_yet_seen(
    team_id: str,
    writer: ChangeWriter,
    change: PlannedChange,
    *,
    others: list[_CountedChange],
    unseen: list[_CountedChange],
    case_id: str,
    now: datetime,
) -> ChangeRefused:
    record = change.record
    overlap = _overlapping_fields(change.fields, others)
    next_step = (
        _person_decides_text(overlap, case_id=case_id)
        if overlap
        else "Your change sets other fields, so read the record again and save it; it goes through unless the "
        "record changes again."
    )
    brief = _brief(writer, change, unseen, case_id)
    logger.info(
        "Refused a change: another writer changed the record while this request ran. event=change_ledger_conflict "
        "request_id=%s record_kind=%s record_key=%s case_id=%s unseen=%s overlap=%s",
        writer.request_id, record.kind.value, record.key, case_id, len(unseen), bool(overlap),
    )
    return ChangeRefused(
        ChangeRefusal.CHANGE_CONFLICT,
        f"{_record_label(change)} was changed while this request was running ({_changes_text(writer, unseen)}), "
        "so this change was not made. The brief shows the record now and what you planned; you have now seen "
        f"this change. {next_step}",
        {"record_kind": record.kind.value, "case_id": case_id, "brief": brief},
        review=_pending_review_for(
            team_id,
            writer,
            change,
            shown_position=unseen[-1].position,
            case_id=case_id,
            brief=brief,
            opened_by=OPENED_BY_CONFLICT,
            now=now,
        ),
    )


def _already_asked(
    writer: ChangeWriter,
    change: PlannedChange,
    *,
    others: list[_CountedChange],
    case_id: str,
    escalated_until: datetime | None = None,
) -> ChangeRefused:
    """Refuse without refreshing or opening a sibling when a review is already waiting for the person (C09)."""

    record = change.record
    brief = _brief(writer, change, others, case_id) if others else {
        "record": _record_label(change),
        "case_id": case_id,
        "changes": [],
        "earlier_changes_not_listed": 0,
        "now": {name: _shown_value(value) for name, value in sorted(change.current.items())},
        "you_planned": {name: _shown_value(value) for name, value in sorted(change.planned.items())},
    }
    details: dict[str, Any] = {
        "record_kind": record.kind.value,
        "case_id": case_id,
        "brief": brief,
        "review_already_asked": True,
    }
    if escalated_until is not None:
        details["escalated_until"] = escalated_until.isoformat()
    logger.info(
        "Refused a change because a change review is already waiting for the person. "
        "event=change_ledger_already_asked request_id=%s record_kind=%s record_key=%s case_id=%s",
        writer.request_id,
        record.kind.value,
        record.key,
        case_id,
    )
    return ChangeRefused(
        ChangeRefusal.NEEDS_PERSON_DECISION,
        f"A change review for {_record_label(change)} ({case_id}) is already waiting for the person in the Inbox, "
        "so this change was not made. Wait for that decision instead of opening another review.",
        details,
    )


def _needs_person(
    team_id: str,
    writer: ChangeWriter,
    change: PlannedChange,
    *,
    others: list[_CountedChange],
    overlap: frozenset[str],
    shown_position: int,
    case_id: str,
    opened_by: str,
    now: datetime,
) -> ChangeRefused:
    record = change.record
    shown = [counted for counted in others if _overlapping_fields(change.fields, [counted])]
    brief = _brief(writer, change, shown, case_id)
    logger.info(
        "Refused a change that sets fields another writer set while this request ran. "
        "event=change_ledger_needs_person request_id=%s record_kind=%s record_key=%s case_id=%s fields=%s",
        writer.request_id, record.kind.value, record.key, case_id, ",".join(sorted(overlap)),
    )
    return ChangeRefused(
        ChangeRefusal.NEEDS_PERSON_DECISION,
        f"{_record_label(change)} was changed while this request was running ({_changes_text(writer, shown)}), "
        f"so this change was not made. {_person_decides_text(overlap, case_id=case_id)}",
        {"record_kind": record.kind.value, "case_id": case_id, "brief": brief},
        review=_pending_review_for(
            team_id,
            writer,
            change,
            shown_position=shown_position,
            case_id=case_id,
            brief=brief,
            opened_by=opened_by,
            now=now,
        ),
    )


def _escalated(
    team_id: str,
    writer: ChangeWriter,
    change: PlannedChange,
    until: datetime,
    *,
    others: list[_CountedChange],
    shown_position: int,
    case_id: str,
    opened_by: str,
    now: datetime,
) -> ChangeRefused:
    record = change.record
    brief = _brief(writer, change, others, case_id) if others else {
        "record": _record_label(change),
        "case_id": case_id,
        "changes": [],
        "earlier_changes_not_listed": 0,
        "now": {name: _shown_value(value) for name, value in sorted(change.current.items())},
        "you_planned": {name: _shown_value(value) for name, value in sorted(change.planned.items())},
    }
    logger.warning(
        "Refused a change to a record several requests conflicted over. event=change_ledger_escalated "
        "request_id=%s record_kind=%s record_key=%s case_id=%s until=%s",
        writer.request_id, record.kind.value, record.key, case_id, until.isoformat(),
    )
    return ChangeRefused(
        ChangeRefusal.NEEDS_PERSON_DECISION,
        f"{_record_label(change)} met {ESCALATION_CASES} or more conflicts between requests within "
        f"{int(ESCALATION_WINDOW.total_seconds() // 60)} minutes, so requests' changes to it wait for the person "
        f"until {until.isoformat()}. This change was not made. Leave the record as it is or ask the person with "
        f"ask_about_change(case_id={case_id!r}, question=...).",
        {"record_kind": record.kind.value, "case_id": case_id, "brief": brief, "escalated_until": until.isoformat()},
        review=_pending_review_for(
            team_id,
            writer,
            change,
            shown_position=shown_position,
            case_id=case_id,
            brief=brief,
            opened_by=opened_by,
            now=now,
        ),
    )


__all__ = [
    "BRIEF_VALUE_LIMIT",
    "COUNTED_WRITERS",
    "CaseState",
    "ChangeRefused",
    "ChangeRequestStore",
    "ChangeType",
    "ChangeWriter",
    "ChangeWriterKind",
    "ESCALATION_CASES",
    "ESCALATION_WINDOW",
    "LEDGER_LOCK_TIMEOUT_MS",
    "LEDGER_RETENTION",
    "OPENED_BY_CONFLICT",
    "OPENED_BY_ESCALATION",
    "OPENED_BY_OVERLAP",
    "PERSON_DECIDED_CASE_STATES",
    "PendingReview",
    "PlannedChange",
    "RecordRef",
    "UnnoticedChange",
    "advance_noticed_positions",
    "check_change",
    "check_live_claim_for_change",
    "close_request",
    "current_position",
    "open_request",
    "planned_values_digest",
    "prune",
    "record_change",
    "record_task_request_state",
    "require_same_request_identity",
    "save_review",
    "unnoticed_changes",
    "update_request_registry_metadata",
    "work_writer",
]
