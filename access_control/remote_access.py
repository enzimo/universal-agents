"""Host-side remote access enforcement from three signed lists (11A.13).

A remote host whose certificate names ``tools`` cannot read the team's access store and may
be disconnected for days. It decides every tool call locally from three signed inputs:

1. **Host certificate ``tools``**: hard upper limit — no tool outside this set may run.
2. **Task access list** (``task_access_list`` on ``custody.confirmed`` and
   ``access.decision``): highest-sequence list for the task, validated against the host's
   own certificate, audience agent, task id, runtime, and authority token.
3. **Team block list** (``UA1_BLOCK_LIST_<team>``, verified via
   ``PersistentTrustStore.verify_block_list``): persisted monotonic sequence across
   restarts, checked for expiry (expired -> run no tools), ``fresh_check`` freshness
   (<= 900 s + clock skew), matching blocks (including unknown-operation -> whole-tool
   block), and person standing (``disabled`` / ``removed`` -> stop tasks immediately).

One-time approvals in ``task_access_list.one_time`` are bound to ``action_digest`` and
recorded durably in SQLite (``OneTimeApprovalLedger``) before execution so a one-time
approval can never be replayed across calls or restarts (while staying idempotent for the
same ``call_operation_id`` on Strands interrupt resume).
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import sqlite3
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Collection, Mapping, Optional

from pydantic import MISSING

from custom_messages.contracts.access_v2 import AccessLevel
from custom_messages.wire.refusals import FrameRefused
from custom_messages.wire.trust import VerifiedRecord, fresh as record_is_fresh
from custom_messages.wire.values import parse_timestamp
from custom_transport.protocol1.bucket_reads import reraise_if_cancelling
from custom_transport.protocol1.state_records import StateRecords
from custom_transport.protocol1.trust_state import PersistentTrustStore
from storage.schema_setup import begin_schema_setup
from storage.sqlite_connection import connect_sqlite

_LOGGER = logging.getLogger(__name__)

_LEVEL_BY_NAME: Mapping[str, AccessLevel] = {
    "read": AccessLevel.READ,
    "write": AccessLevel.WRITE,
    "full": AccessLevel.FULL,
}


def _utc(moment: datetime) -> datetime:
    if moment.tzinfo is None:
        return moment.replace(tzinfo=timezone.utc)
    return moment.astimezone(timezone.utc)


def certificate_tools(certificate: Any) -> Optional[frozenset[str]]:
    """Return the host certificate's ``tools`` set, or ``None`` when the certificate names none.

    A certificate with an explicit empty list ``[]`` returns ``frozenset()`` (remote host
    permitted to run zero tools), distinct from ``None`` (main-machine host reading the
    access store directly).
    """

    raw = getattr(certificate, "tools", None)
    if raw is None or raw is MISSING:
        return None
    return frozenset(str(tool_id) for tool_id in raw)


def validate_task_access_list(
    raw_list: Mapping[str, Any],
    *,
    host_tools: Collection[str],
    expected_holder: str,
    expected_task_id: str,
    expected_runtime: str,
    expected_root_task_id: Optional[str],
    expected_person_ref: Optional[str],
    is_system_work: bool = False,
    at_prefix: str = "/body/access_list",
) -> dict[str, Any]:
    """Validate an incoming ``task_access_list`` against the host's own certificate and task token.

    Enforces every handler check specified in ``contracts/messages/v1/README.md``
    ("The task's access list") and raises ``FrameRefused("invalid_body", ..., at=...)`` on
    any violation.
    """

    allowed_tools = frozenset(host_tools)
    if str(raw_list.get("holder") or "") != expected_holder:
        raise FrameRefused(
            "invalid_body",
            "task_access_list holder does not match the audience agent",
            at=f"{at_prefix}/holder",
        )
    if str(raw_list.get("task_id") or "") != expected_task_id:
        raise FrameRefused(
            "invalid_body",
            "task_access_list task_id does not match the frame's task",
            at=f"{at_prefix}/task_id",
        )
    if str(raw_list.get("runtime") or "") != expected_runtime:
        raise FrameRefused(
            "invalid_body",
            "task_access_list runtime does not match this host",
            at=f"{at_prefix}/runtime",
        )
    if expected_root_task_id is not None and str(raw_list.get("root_task_id") or "") != expected_root_task_id:
        raise FrameRefused(
            "invalid_body",
            "task_access_list root_task_id does not match the task's authority token",
            at=f"{at_prefix}/root_task_id",
        )

    list_person = raw_list.get("person")
    list_person_str = str(list_person).strip() if isinstance(list_person, str) and list_person.strip() else None
    if is_system_work:
        if list_person_str is not None:
            raise FrameRefused(
                "invalid_body",
                "system-work task_access_list must omit person",
                at=f"{at_prefix}/person",
            )
    elif expected_person_ref is not None and list_person_str != expected_person_ref:
        raise FrameRefused(
            "invalid_body",
            "task_access_list person does not match the task's authority token",
            at=f"{at_prefix}/person",
        )

    tools_raw = raw_list.get("tools") or ()
    seen_tools: set[str] = set()
    for idx, entry in enumerate(tools_raw):
        tool_id = str(entry.get("tool_id") or "")
        if tool_id not in allowed_tools:
            raise FrameRefused(
                "invalid_body",
                f"task_access_list tool {tool_id!r} is not on this host certificate's tools list",
                at=f"{at_prefix}/tools/{idx}/tool_id",
            )
        if tool_id in seen_tools:
            raise FrameRefused(
                "invalid_body",
                f"task_access_list names tool {tool_id!r} twice",
                at=f"{at_prefix}/tools/{idx}/tool_id",
            )
        seen_tools.add(tool_id)

    one_time_raw = raw_list.get("one_time") or ()
    seen_approvals: set[str] = set()
    for idx, entry in enumerate(one_time_raw):
        tool_id = str(entry.get("tool_id") or "")
        if tool_id not in allowed_tools:
            raise FrameRefused(
                "invalid_body",
                f"task_access_list one_time tool {tool_id!r} is not on this host certificate's tools list",
                at=f"{at_prefix}/one_time/{idx}/tool_id",
            )
        approval_id = str(entry.get("approval_id") or "")
        if approval_id in seen_approvals:
            raise FrameRefused(
                "invalid_body",
                f"task_access_list names one-time approval {approval_id!r} twice",
                at=f"{at_prefix}/one_time/{idx}/approval_id",
            )
        seen_approvals.add(approval_id)

    return dict(raw_list)


@dataclass(frozen=True)
class RemoteToolGrant:
    tool_id: str
    level: AccessLevel
    fresh_check: bool


@dataclass(frozen=True)
class RemoteOneTimeApproval:
    approval_id: str
    tool_id: str
    level: AccessLevel
    action_digest: str


@dataclass(frozen=True)
class ParsedTaskAccessList:
    sequence: int
    holder: str
    task_id: str
    root_task_id: str
    person: Optional[str]
    runtime: str
    issued_at: datetime
    ends_at: datetime
    tools: Mapping[str, RemoteToolGrant]
    one_time: tuple[RemoteOneTimeApproval, ...]

    @classmethod
    def from_raw(cls, raw: Mapping[str, Any]) -> "ParsedTaskAccessList":
        tools: dict[str, RemoteToolGrant] = {}
        for item in raw.get("tools") or ():
            tool_id = str(item["tool_id"])
            tools[tool_id] = RemoteToolGrant(
                tool_id=tool_id,
                level=_LEVEL_BY_NAME[str(item["level"])],
                fresh_check=bool(item["fresh_check"]),
            )
        one_time = tuple(
            RemoteOneTimeApproval(
                approval_id=str(item["approval_id"]),
                tool_id=str(item["tool_id"]),
                level=_LEVEL_BY_NAME[str(item["level"])],
                action_digest=str(item["action_digest"]),
            )
            for item in (raw.get("one_time") or ())
        )
        raw_person = raw.get("person")
        person = str(raw_person).strip() if isinstance(raw_person, str) and raw_person.strip() else None
        return cls(
            sequence=int(raw["sequence"]),
            holder=str(raw["holder"]),
            task_id=str(raw["task_id"]),
            root_task_id=str(raw["root_task_id"]),
            person=person,
            runtime=str(raw["runtime"]),
            issued_at=parse_timestamp(str(raw["issued_at"])),
            ends_at=parse_timestamp(str(raw["ends_at"])),
            tools=tools,
            one_time=one_time,
        )


class OneTimeApprovalLedger:
    """Durable SQLite store recording one-time approval consumption before tool execution.

    Guarantees each ``(team_id, approval_id)`` is consumed at most once across calls and
    process restarts while allowing the same ``call_operation_id`` to retry idempotently
    after a Strands interrupt resume.
    """

    def __init__(self, db_path: Path) -> None:
        self._db_path = Path(db_path)
        self._lock = threading.Lock()
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            begin_schema_setup(conn, __name__)
            conn.execute(
                """CREATE TABLE IF NOT EXISTS remote_one_time_approval_uses (
                    team_id TEXT NOT NULL,
                    approval_id TEXT NOT NULL,
                    task_id TEXT NOT NULL,
                    tool_id TEXT NOT NULL,
                    action_digest TEXT NOT NULL,
                    call_operation_id TEXT NOT NULL,
                    consumed_at TEXT NOT NULL,
                    PRIMARY KEY (team_id, approval_id)
                )"""
            )
            conn.commit()

    def _connect(self) -> sqlite3.Connection:
        return connect_sqlite(self._db_path)

    def try_consume(
        self,
        *,
        team_id: str,
        approval_id: str,
        task_id: str,
        tool_id: str,
        action_digest: str,
        call_operation_id: str,
        now: datetime,
    ) -> bool:
        """Atomically record use of ``approval_id``; returns False if already spent by another call."""

        now_iso = _utc(now).isoformat()
        with self._lock:
            with self._connect() as conn:
                conn.execute("BEGIN IMMEDIATE")
                try:
                    row = conn.execute(
                        """SELECT call_operation_id, action_digest
                           FROM remote_one_time_approval_uses
                           WHERE team_id = ? AND approval_id = ?""",
                        (team_id, approval_id),
                    ).fetchone()
                    if row is not None:
                        existing_op, existing_digest = str(row[0]), str(row[1])
                        conn.rollback()
                        return (
                            bool(call_operation_id)
                            and existing_op == call_operation_id
                            and existing_digest == action_digest
                        )
                    conn.execute(
                        """INSERT INTO remote_one_time_approval_uses (
                            team_id, approval_id, task_id, tool_id,
                            action_digest, call_operation_id, consumed_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?)""",
                        (team_id, approval_id, task_id, tool_id, action_digest, call_operation_id, now_iso),
                    )
                    conn.commit()
                    return True
                except BaseException:
                    conn.rollback()
                    raise

    def is_consumed(self, team_id: str, approval_id: str, *, call_operation_id: str = "") -> bool:
        with self._lock:
            with self._connect() as conn:
                row = conn.execute(
                    """SELECT call_operation_id
                       FROM remote_one_time_approval_uses
                       WHERE team_id = ? AND approval_id = ?""",
                    (team_id, approval_id),
                ).fetchone()
                if row is None:
                    return False
                if call_operation_id and str(row[0]) == call_operation_id:
                    return False
                return True


@dataclass(frozen=True)
class RemoteAccessDecision:
    """Result of deciding a tool call on a remote host from the three signed lists."""

    allowed: bool
    tool_id: str
    operation: str
    level: AccessLevel
    reason: str
    code: str
    wait_for_fresh_block_list: bool = False
    stop_task_person_standing: Optional[str] = None
    consumed_approval_id: Optional[str] = None


class RemoteBlockListState:
    """Verified, monotonic per-team ``block_list`` state backed by ``PersistentTrustStore``."""

    def __init__(
        self,
        *,
        team_id: str,
        trust: PersistentTrustStore,
        on_person_stopped: Optional[Callable[[str, str], None]] = None,
        logger: logging.Logger = _LOGGER,
    ) -> None:
        self._team_id = team_id
        self._trust = trust
        self._on_person_stopped = on_person_stopped
        self._logger = logger
        self._lock = threading.Lock()
        self._latest: Optional[VerifiedRecord] = None
        # Who the newest list names as stopped, with the standing last reported for each.
        # A person the newest list no longer names is forgotten, so being listed again
        # (restored, then disabled once more) is reported again.
        self._notified_departed: dict[str, str] = {}

    @property
    def latest(self) -> Optional[VerifiedRecord]:
        with self._lock:
            return self._latest

    def ingest_bytes(self, raw: bytes, *, now: datetime) -> VerifiedRecord:
        """Verify and install a raw ``block_list`` record, refusing rollback across restarts."""

        record = self._trust.verify_block_list(raw, team=self._team_id, now=_utc(now))
        newly_stopped: list[tuple[str, str]] = []
        with self._lock:
            if self._latest is None or record.document.sequence >= self._latest.document.sequence:
                self._latest = record
                listed: dict[str, str] = {}
                for entry in getattr(record.body, "people", ()) or ():
                    person_ref = str(entry.person)
                    standing = str(entry.standing)
                    listed[person_ref] = standing
                    if self._notified_departed.get(person_ref) != standing:
                        newly_stopped.append((person_ref, standing))
                self._notified_departed = listed
        if self._on_person_stopped is not None:
            for person_ref, standing in newly_stopped:
                try:
                    self._on_person_stopped(person_ref, standing)
                except Exception:
                    self._logger.exception(
                        "Failed to notify person standing stop from block_list. "
                        "event=remote_block_list_stop_callback_failed team=%s person=%s standing=%s",
                        self._team_id,
                        person_ref,
                        standing,
                    )
        return record

    def current_valid(self, now: datetime) -> Optional[VerifiedRecord]:
        """Return the newest verified block list iff unexpired at ``now``."""

        now_utc = _utc(now)
        with self._lock:
            record = self._latest
        if record is None:
            return None
        expires_at = parse_timestamp(record.document.expires_at)
        if expires_at <= now_utc:
            return None
        return record

    def is_fresh(self, now: datetime) -> bool:
        record = self.current_valid(now)
        if record is None:
            return False
        return record_is_fresh(record, _utc(now))

    def person_standing(self, person_ref: Optional[str], *, now: datetime) -> Optional[str]:
        if not person_ref:
            return None
        record = self.current_valid(now)
        if record is None:
            return None
        for entry in getattr(record.body, "people", ()) or ():
            if str(entry.person) == person_ref:
                return str(entry.standing)
        return None


def _block_matches(
    block: Any,
    *,
    tool_id: str,
    operation: str,
    known_tool_operations: Optional[Collection[str]],
    agent_id: str,
    agent_type: str,
    person_ref: Optional[str],
    root_task_id: str,
    schedule_id: Optional[str],
) -> bool:
    if str(block.tool_id) != tool_id:
        return False

    block_op = getattr(block, "operation", None)
    if block_op is not None and block_op is not MISSING:
        op_str = str(block_op)
        if op_str != operation:
            # Per contract: a block naming an operation the host's tool no longer has
            # stops the whole tool, as in the access store.
            if known_tool_operations is not None and op_str in known_tool_operations:
                return False

    req = getattr(block, "request", None)
    if req is not None and req is not MISSING:
        if str(req.root_task_id) != root_task_id or str(req.person) != (person_ref or ""):
            return False

    subj = block.subject
    kind = str(subj.kind)
    if kind == "team":
        return True
    if kind == "agent_type":
        return str(subj.agent_type) == agent_type
    if kind == "agent":
        return str(subj.agent) == agent_id
    if kind == "person":
        return bool(person_ref) and str(subj.person) == person_ref
    if kind == "schedule":
        return bool(schedule_id) and str(subj.schedule_id) == schedule_id
    return False


class RemoteAccessDecider:
    """Decides tool calls on a remote host from certificate tools, task access lists, and block list."""

    def __init__(
        self,
        *,
        team_id: str,
        runtime_id: str,
        host_tools_fn: Callable[[], Optional[frozenset[str]]],
        block_list_state: RemoteBlockListState,
        one_time_ledger: OneTimeApprovalLedger,
        known_operations_fn: Optional[Callable[[str], Optional[Collection[str]]]] = None,
        clock: Optional[Callable[[], datetime]] = None,
        logger: logging.Logger = _LOGGER,
    ) -> None:
        self._team_id = team_id
        self._runtime_id = runtime_id
        self._host_tools_fn = host_tools_fn
        self._block_list_state = block_list_state
        self._one_time_ledger = one_time_ledger
        self._known_operations_fn = known_operations_fn
        self._clock: Callable[[], datetime] = clock or (lambda: datetime.now(timezone.utc))
        self._logger = logger
        self._lock = threading.Lock()
        self._task_lists: dict[str, ParsedTaskAccessList] = {}

    def install_task_access_list(
        self,
        raw_list: Mapping[str, Any],
        *,
        expected_holder: str,
        expected_task_id: str,
        expected_root_task_id: Optional[str],
        expected_person_ref: Optional[str],
        is_system_work: bool = False,
        at_prefix: str = "/body/access_list",
    ) -> bool:
        """Validate and store ``raw_list`` iff its sequence exceeds any list already held for the task."""

        host_tools = self._host_tools_fn()
        if host_tools is None:
            raise FrameRefused(
                "invalid_body",
                "task_access_list received on a host whose certificate names no tools",
                at=at_prefix,
            )
        validated = validate_task_access_list(
            raw_list,
            host_tools=host_tools,
            expected_holder=expected_holder,
            expected_task_id=expected_task_id,
            expected_runtime=self._runtime_id,
            expected_root_task_id=expected_root_task_id,
            expected_person_ref=expected_person_ref,
            is_system_work=is_system_work,
            at_prefix=at_prefix,
        )
        parsed = ParsedTaskAccessList.from_raw(validated)
        with self._lock:
            existing = self._task_lists.get(expected_task_id)
            if existing is not None and parsed.sequence <= existing.sequence:
                return False
            self._task_lists[expected_task_id] = parsed
            return True

    def current_task_list(self, task_id: str) -> Optional[ParsedTaskAccessList]:
        with self._lock:
            return self._task_lists.get(task_id)

    def clear_task(self, task_id: str) -> None:
        with self._lock:
            self._task_lists.pop(task_id, None)

    def decide(
        self,
        *,
        task_id: str,
        root_task_id: str,
        agent_id: str,
        agent_type: str,
        person_ref: Optional[str],
        schedule_id: Optional[str],
        tool_id: str,
        operation: str,
        level: AccessLevel,
        action_digest: Optional[str] = None,
        call_operation_id: str = "",
        consume_one_time: bool = True,
        now: Optional[datetime] = None,
    ) -> RemoteAccessDecision:
        """Decide one tool call from the host's three signed lists."""

        now_utc = _utc(now or self._clock())

        # 1. Host certificate tools list is a hard upper limit (absent -> remote host runs no tools).
        host_tools = self._host_tools_fn()
        if host_tools is None:
            return RemoteAccessDecision(
                allowed=False,
                tool_id=tool_id,
                operation=operation,
                level=level,
                reason="This host's certificate does not declare a tool list, so it cannot run tools remotely.",
                code="no_host_tool_list",
            )
        if tool_id not in host_tools:
            return RemoteAccessDecision(
                allowed=False,
                tool_id=tool_id,
                operation=operation,
                level=level,
                reason=f"Tool {tool_id!r} is not permitted on this host's certificate.",
                code="outside_host_tools",
            )

        # 2. Unexpired verified team block list must be present.
        block_record = self._block_list_state.current_valid(now_utc)
        if block_record is None:
            return RemoteAccessDecision(
                allowed=False,
                tool_id=tool_id,
                operation=operation,
                level=level,
                reason="No unexpired signed team block list is available on this host.",
                code="block_list_missing_or_expired",
            )

        # 3. Person standing check (disabled/removed -> refuse and signal immediate stop).
        standing = self._block_list_state.person_standing(person_ref, now=now_utc)
        if standing is not None:
            return RemoteAccessDecision(
                allowed=False,
                tool_id=tool_id,
                operation=operation,
                level=level,
                reason=f"Work for this person cannot run because their standing is {standing}.",
                code="person_stopped",
                stop_task_person_standing=standing,
            )

        # 4. Block list evaluation (always overrides grants and one-time approvals).
        known_ops = self._known_operations_fn(tool_id) if self._known_operations_fn is not None else None
        for block in getattr(block_record.body, "blocks", ()) or ():
            if _block_matches(
                block,
                tool_id=tool_id,
                operation=operation,
                known_tool_operations=known_ops,
                agent_id=agent_id,
                agent_type=agent_type,
                person_ref=person_ref,
                root_task_id=root_task_id,
                schedule_id=schedule_id,
            ):
                return RemoteAccessDecision(
                    allowed=False,
                    tool_id=tool_id,
                    operation=operation,
                    level=level,
                    reason=f"Blocked by team block list entry {block.block_id}.",
                    code="blocked",
                )

        # 5. Task access list check (must exist, match holder/task, and be unexpired).
        task_list = self.current_task_list(task_id)
        if task_list is None:
            return RemoteAccessDecision(
                allowed=False,
                tool_id=tool_id,
                operation=operation,
                level=level,
                reason="No signed task access list has been received for this task.",
                code="missing_task_access_list",
            )
        if task_list.ends_at <= now_utc:
            return RemoteAccessDecision(
                allowed=False,
                tool_id=tool_id,
                operation=operation,
                level=level,
                reason="The task's signed access list has expired.",
                code="task_access_list_expired",
            )
        if task_list.holder != agent_id or task_list.root_task_id != root_task_id:
            return RemoteAccessDecision(
                allowed=False,
                tool_id=tool_id,
                operation=operation,
                level=level,
                reason="The task's access list does not match this holder or request.",
                code="task_access_list_mismatch",
            )

        tool_grant = task_list.tools.get(tool_id)
        if tool_grant is not None and tool_grant.level.covers(level):
            if tool_grant.fresh_check and not record_is_fresh(block_record, now_utc):
                return RemoteAccessDecision(
                    allowed=False,
                    tool_id=tool_id,
                    operation=operation,
                    level=level,
                    reason=(
                        f"Tool {tool_id!r} requires a fresh block list (<= 15 minutes old); "
                        "waiting to reconnect."
                    ),
                    code="fresh_check_stale",
                    wait_for_fresh_block_list=True,
                )
            return RemoteAccessDecision(
                allowed=True,
                tool_id=tool_id,
                operation=operation,
                level=level,
                reason="Allowed by signed task access list.",
                code="allowed",
            )

        # 6. One-time approval bound to exact action_digest (durably consumed before execution).
        if action_digest:
            requires_fresh = bool(tool_grant.fresh_check) if tool_grant is not None else False
            for approval in task_list.one_time:
                if (
                    approval.tool_id == tool_id
                    and approval.level.covers(level)
                    and approval.action_digest == action_digest
                ):
                    if requires_fresh and not record_is_fresh(block_record, now_utc):
                        return RemoteAccessDecision(
                            allowed=False,
                            tool_id=tool_id,
                            operation=operation,
                            level=level,
                            reason=(
                                f"Tool {tool_id!r} requires a fresh block list (<= 15 minutes old); "
                                "waiting to reconnect."
                            ),
                            code="fresh_check_stale",
                            wait_for_fresh_block_list=True,
                        )
                    if not consume_one_time:
                        if self._one_time_ledger.is_consumed(
                            self._team_id,
                            approval.approval_id,
                            call_operation_id=call_operation_id,
                        ):
                            continue
                        return RemoteAccessDecision(
                            allowed=True,
                            tool_id=tool_id,
                            operation=operation,
                            level=level,
                            reason="Allowed by one-time approval (preview).",
                            code="allowed_one_time_preview",
                            consumed_approval_id=approval.approval_id,
                        )
                    if self._one_time_ledger.try_consume(
                        team_id=self._team_id,
                        approval_id=approval.approval_id,
                        task_id=task_id,
                        tool_id=tool_id,
                        action_digest=action_digest,
                        call_operation_id=call_operation_id,
                        now=now_utc,
                    ):
                        return RemoteAccessDecision(
                            allowed=True,
                            tool_id=tool_id,
                            operation=operation,
                            level=level,
                            reason=f"Allowed by one-time approval {approval.approval_id}.",
                            code="allowed_one_time",
                            consumed_approval_id=approval.approval_id,
                        )

        return RemoteAccessDecision(
            allowed=False,
            tool_id=tool_id,
            operation=operation,
            level=level,
            reason=f"Task access list does not grant {level.value} on {tool_id!r}.",
            code="not_granted",
        )


class RemoteBlockListWatcher:
    """Watches ``UA1_BLOCK_LIST_<team>`` and feeds verified updates into ``RemoteBlockListState``."""

    def __init__(
        self,
        *,
        team_id: str,
        records_fn: Callable[[], Optional[StateRecords]],
        state: RemoteBlockListState,
        clock: Optional[Callable[[], datetime]] = None,
        retry_delay_seconds: float = 2.0,
        logger: logging.Logger = _LOGGER,
    ) -> None:
        self._team_id = team_id
        self._records_fn = records_fn
        self._state = state
        self._clock: Callable[[], datetime] = clock or (lambda: datetime.now(timezone.utc))
        self._retry_delay = max(0.1, float(retry_delay_seconds))
        self._logger = logger

    async def sync_once(self) -> bool:
        """Fetch and verify the current ``block_list`` once from ``UA1_BLOCK_LIST_<team>``."""

        records = self._records_fn()
        if records is None:
            return False
        raw = await records.raw("block_list", self._team_id)
        if raw is None:
            return False
        self._state.ingest_bytes(raw[1], now=self._clock())
        return True

    async def run(self, stop: asyncio.Event) -> None:
        """Continuously watch ``UA1_BLOCK_LIST_<team>`` until ``stop`` is set."""

        while not stop.is_set():
            records = self._records_fn()
            if records is None:
                with contextlib.suppress(asyncio.TimeoutError):
                    await asyncio.wait_for(stop.wait(), timeout=self._retry_delay)
                continue
            try:
                async with contextlib.aclosing(
                    records.watch("block_list", self._team_id, team=self._team_id)
                ) as changes:
                    async for key, raw in changes:
                        if stop.is_set():
                            return
                        if key != self._team_id or raw is None:
                            continue
                        try:
                            self._state.ingest_bytes(raw, now=self._clock())
                        except FrameRefused as refused:
                            self._logger.warning(
                                "Refused invalid team block_list update. "
                                "event=remote_block_list_update_refused team=%s code=%s at=%s",
                                self._team_id,
                                refused.code,
                                refused.at,
                            )
            except asyncio.CancelledError:
                raise
            except Exception as error:
                reraise_if_cancelling(
                    error,
                    logger=self._logger,
                    event="remote_block_list_watch_cancelled_with_error",
                    context=f"team={self._team_id}",
                )
                self._logger.warning(
                    "Block list watch disconnected; retrying. "
                    "event=remote_block_list_watch_retrying team=%s error=%s",
                    self._team_id,
                    error,
                )
            with contextlib.suppress(asyncio.TimeoutError):
                await asyncio.wait_for(stop.wait(), timeout=self._retry_delay)


__all__ = [
    "OneTimeApprovalLedger",
    "ParsedTaskAccessList",
    "RemoteAccessDecider",
    "RemoteAccessDecision",
    "RemoteBlockListState",
    "RemoteBlockListWatcher",
    "RemoteOneTimeApproval",
    "RemoteToolGrant",
    "certificate_tools",
    "validate_task_access_list",
]
