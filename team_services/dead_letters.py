"""Team-services protocol 1 dead-letter watch, CRIT-1 sweep, orphan cleanup, and unified departure deletion.

Implements step 4's team-services responsibilities (``contracts/messages/v1/README.md`` "Dead letters"):
- **Notice watch (A5, C02, C03, C04, C05, C10, C22, F7):** pulls signed ``dlq.notice`` frames
  from ``dlq~<team>`` on ``UA1_DLQ_<team>``, verifies each notice against the team's trust store,
  checks its raw copy's size and SHA-256, immediately deletes any newly fetched raw copy
  naming a departed person (never surfacing departed ``upgrade_old_format`` prompt text),
  summarizes permanently invalid notices, commits the administrators' ``AccessNoticeV1`` and
  per-``(team_id, issuer_runtime, copy_id)`` + per-original receipts atomically in
  ``AccessRepository``, sends one chat notice through the injectable ``ChatNoticeSender`` port
  (protocol 1 ``person.notify`` with ``recipient: {"type": "administrators"}`` via
  ``Protocol1AdminNoticeSender``), and holds a batch with ``+WPI`` whenever storing the Inbox notice and
  receipts fails so outages never burn ``dlq~<team>`` deliveries and recovery cannot duplicate
  chat alerts. If the process crashes after committing the Inbox notice and receipts but before
  the chat send completes, that batch's chat copy is lost (the Inbox notice is durable; a
  per-notice chat-sent record is tracked as a follow-up).
- **Recovery scan (C03, C10):** scans ``UA1_DLQ_<team>`` up to ``dlq~<team>``'s ``cutoff_seq``
  using persisted per-stream scan cursors and per-copy receipts to recover notices stranded by
  crash loops (resetting automatically if a recreated stream's sequence range starts over).
- **CRIT-1 sweep (A4, C08, C15):** sweeps ``UA1_PART_<team>~0..N-1``, ``UA1_POOL_WORK_<team>``,
  and ``UA1_EDGE_WORK_<team>`` (never ``UA1_TEAM_WORK_<team>``, which belongs to the installation
  authority) using ``sweep_exhausted_streams``.
- **Shared raw-copy maintenance scan (C01, C04):** walks ``ua.v1.<team>.*.dlq.raw.*`` once per
  pass to delete both any copy naming a departed person and any orphaned raw copy older than
  the grace period (``max_deliveries * ack_wait_seconds`` plus margin) that has no matching notice.
- **Unified departure operation (A6, C04, C06, C11):** serves ``team.delete_person_data`` on
  ``svc.team`` (replacing unreleased ``blobs.delete_person``), running blob ownership removal +
  deletion and bounded-budget dead-letter raw-copy scanning with at most one background
  continuation per ``(team, person)`` that returns cumulative progress counts on ``retry_later``
  and joins on repeat calls without re-running blob deletion or starting a second scan.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import logging
import time
from dataclasses import dataclass, replace
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Collection, Mapping, Optional, Protocol, Sequence, get_args

from nats.errors import TimeoutError as NatsTimeoutError
from nats.js.errors import NotFoundError
from pydantic import TypeAdapter, ValidationError

from ua_kernel.person_roles import PERSON_ROLE_ADMIN, is_administrator
from access_control.people_directory import PeopleDirectory, PersonNow
from custom_messages.contracts.access_v2 import AccessNoticeKind, AccessNoticeV1, PersonStanding
from custom_messages.wire.encoding import b64url
from custom_messages.wire.frame import Receiver, VerifiedFrame, wire_optional
from custom_messages.wire.kinds import DEFAULT_PARTITION_COUNT, INSTALLATION_SCOPE
from custom_messages.wire.models import (
    DlqNoticeBody,
    PersonNotifyBodyReasonCode,
    RuntimeId,
    TeamDeletePersonDataBody,
)
from custom_messages.wire.queues import (
    edge_from_work_subject,
    edge_stream_name,
    edge_subjects_filter,
)
from custom_messages.wire.refusals import FrameRefused
from custom_transport.protocol1.contract_files import transport as contract_transport
from custom_transport.protocol1.dead_letters import (
    DEFAULT_NEAR_EXPIRY_MARGIN_SECONDS,
    PEER_REVOCATIONS_NAK_DELAY_SECONDS,
    DeadLetterSetter,
    DeliveryAdvisoryWatch,
    DurableRefusalAction,
    NearExpiryMessage,
    OldEnvelopeSummary,
    StoredStreamMessage,
    SweepSummary,
    bind_dlq_notice_consumer,
    end_pull_subscription,
    check_stream_near_expiry,
    classify_durable_refusal,
    consumer_cutoff_seq,
    consumer_info,
    delete_stream_message,
    dlq_advisory_team_consumer_name,
    dlq_notice_consumer_name,
    dlq_notice_subject,
    dlq_notice_wildcard_subject,
    dlq_raw_subject,
    dlq_raw_wildcard_subject,
    dlq_stream_name,
    extract_old_envelope_summary,
    format_near_expiry_notice,
    get_stream_message,
    hold_with_in_progress,
    list_consumers,
    message_stored_timestamp_ns,
    parse_dlq_notice_subject,
    parse_dlq_raw_subject,
    raw_copy_names_person,
    stream_info,
    stream_subject_counts,
    sweep_exhausted_streams,
)
from protocol1_durable.durable_outbox import Protocol1DurableOutbox, jetstream_for_host
from custom_transport.protocol1.joining import AUTHORITY_RUNTIME
from custom_transport.protocol1.live import LiveHost, answer_headers, utc_now
from storage.access_repository import AccessRepository
from storage.protocol1_durable_repository import Protocol1DurableOutboxRepository
from team_services.blobs import BlobService
from team_services.people import GATEWAY_ROLE, command_person
from storage.protocol1_durable_types import OperationFamily

_LOGGER = logging.getLogger(__name__)

# Notice watch batching and quiet-window limits for administrator dead-letter reports.
WATCH_BATCH = 200
REPORT_QUIET_MINUTES = 15
LISTED_IN_NOTICE = 10
DEAD_LETTER_NOTICE_REASON = "messages_set_aside"

# UA1_DLQ_<team> retention from contracts/messages/v1/transport.yaml (30 days + 60s).
DLQ_MAX_AGE_SECONDS = 2_592_060
DLQ_RETENTION_DAYS = 30
# Keep per-copy reporting receipts strictly longer than UA1_DLQ_<team>'s max_age_seconds (C10).
RECEIPT_RETENTION_SECONDS = DLQ_MAX_AGE_SECONDS + 3_600
# Orphan grace: max_deliveries (20) * ack_wait_seconds (60) + 5m margin (C01).
DEFAULT_ORPHAN_GRACE_SECONDS = 20 * 60 + 300
# Bounded raw-copy scan time budget inside team.delete_person_data's 30s expiry (C04).
DEFAULT_DELETE_BUDGET_SECONDS = 15.0
# Per-pass time budget for periodic raw-copy and recovery scans so upkeep stays responsive (C20).
DEFAULT_SCAN_BUDGET_SECONDS = 10.0
# Batch size for receipt lookups during UA1_DLQ recovery scans (C20).
_RECOVERY_LOOKUP_BATCH = 100
# Bounded in-memory cache of notice ids already sent to chat while awaiting Inbox store recovery (C22).
_MAX_CHAT_SENT_CACHE = 1024
# Default ack_wait_seconds for dlq~<team> from contracts/messages/v1/transport.yaml.
DEFAULT_NOTICE_ACK_WAIT_SECONDS = 60.0

TEAM_PERSON_DATA_KINDS = ("team.delete_person_data",)
TEAM_PERSON_DATA_SIDE_BY_SIDE_KINDS = frozenset(TEAM_PERSON_DATA_KINDS)

_DEPARTED_STANDINGS = frozenset({PersonStanding.DISABLED, PersonStanding.REMOVED})
_SHORT_TEXT_MAX = 500
_LONG_TEXT_MAX = 32768
_RECORD_ID_MAX = 128
_NOTIFY_REASON_CODES: frozenset[str] = frozenset(
    str(code) for code in get_args(PersonNotifyBodyReasonCode.model_fields["code"].annotation)
)
_INBOX_TITLE_MAX = 400
_INBOX_SUMMARY_MAX = 4000
_RUNTIME_ID_ADAPTER: TypeAdapter[str] = TypeAdapter(RuntimeId)

_REASON_WORDS: Mapping[str, str] = {
    "malformed": "the message was malformed and could not be read",
    "too_large": "the message exceeded the protocol 1 frame size limit",
    "bad_header": "the message's NATS headers did not match its signed frame",
    "unknown_protocol": "the message used an unsupported protocol version",
    "unknown_kind": "this release does not know the message's kind",
    "unknown_key": "the sender's signing key or certificate was not trusted",
    "bad_signature": "the message's signature did not verify",
    "revoked": "the sender's certificate or key was revoked",
    "wrong_issuer": "the sender's issuer fields did not match its certificate",
    "wrong_sender": "the sender's role is not allowed to send this message kind",
    "wrong_audience": "the message was addressed to a different audience",
    "subject_mismatch": "the NATS subject did not match the signed frame",
    "expired": "the message expired before it could be handled",
    "not_yet_valid": "the message's validity window was in the future",
    "bad_authority": "the message's authority token failed verification",
    "invalid_body": "the message's body failed schema validation",
    "replay": "the message replayed an earlier message id with different bytes",
    "handler_failed": "handling it kept failing",
    "delivery_limit": "it ran out of allowed deliveries before a receiver could set it aside",
    "upgrade_drain": "it was waiting in a queue during a contract upgrade and could not be handled",
    "upgrade_old_format": "it was still queued in the pre-0.10 format at the upgrade",
}


class _ReportingUnavailableError(RuntimeError):
    """Internal signal that storing the Inbox notice and receipts failed for the current batch (C22, F7)."""


class ChatNoticeSender(Protocol):
    """Port for sending a dead-letter administrator alert to chat (C05)."""

    async def send_notice(self, *, title: str, text: str, notice_id: str, reason: str) -> bool: ...


@dataclass(frozen=True)
class FormattedAdminNotice:
    """Plain-language title and summary sent to administrators' Inbox and chat."""

    title: str
    text: str


@dataclass(frozen=True)
class _VerifiedNoticeItem:
    issuer_runtime: str
    copy_id: str
    reason: str
    original_subject: str
    original_stream: str
    original_stream_sequence: int
    deliveries: int
    release: str
    issued_at: str
    claimed_kind: Optional[str]
    claimed_message_id: Optional[str]
    pointer: Optional[str]
    raw_stored: bool
    raw_size: int
    raw_status: str  # "ok", "not_stored", "missing", "mismatch", "departed_deleted"
    raw_sha256: str = ""
    old_envelope: Optional[OldEnvelopeSummary] = None
    person_labels: tuple[str, ...] = ()
    is_admin_notify: bool = False


@dataclass(frozen=True)
class _InvalidNoticeItem:
    subject_runtime: str
    copy_id: str
    refusal_code: str
    subject: str
    stream_seq: int
    subject_valid: bool = False
    display_runtime: Optional[str] = None


@dataclass(frozen=True)
class RawCopyScanReport:
    """Outcome of one shared ``UA1_DLQ_<team>`` raw-copy maintenance pass (C01, C04, C20)."""

    copies_scanned: int
    departed_deleted: int
    orphans_deleted: int
    budget_reached: bool = False
    duration_ms: float = 0.0


@dataclass(frozen=True)
class DeadLetterMaintenanceReport:
    """Summary of one ``DeadLetterService.maintain`` run."""

    sweep: SweepSummary
    recovered_notices: int
    raw_scan: RawCopyScanReport
    receipts_pruned: int


@dataclass(frozen=True)
class PersonDataDeleteReply:
    """Structured outcome of ``TeamPersonDepartureService.delete_person_data``."""

    outcome: str  # "ok", "retry_later", "not_allowed", "runtime_error"
    owners_removed: int = 0
    blobs_deleted: int = 0
    blobs_kept: int = 0
    dlq_copies_deleted: int = 0
    dlq_copies_kept: int = 0
    message: Optional[str] = None

    def to_wire_body(self) -> dict[str, Any]:
        if self.outcome == "ok":
            return {
                "outcome": "ok",
                "owners_removed": self.owners_removed,
                "blobs_deleted": self.blobs_deleted,
                "blobs_kept": self.blobs_kept,
                "dlq_copies_deleted": self.dlq_copies_deleted,
                "dlq_copies_kept": self.dlq_copies_kept,
            }
        if self.outcome == "retry_later":
            body: dict[str, Any] = {
                "outcome": "retry_later",
                "owners_removed": self.owners_removed,
                "blobs_deleted": self.blobs_deleted,
                "blobs_kept": self.blobs_kept,
                "dlq_copies_deleted": self.dlq_copies_deleted,
                "dlq_copies_kept": self.dlq_copies_kept,
            }
            if self.message:
                body["message"] = _short_message(self.message)
            return body
        return {
            "outcome": self.outcome,
            "message": _short_message(self.message or "Departed person data deletion failed."),
        }


@dataclass
class _DepartureRun:
    """Single active departure deletion (initial phase + optional background continuation) per person (C04, C11, C19)."""

    person_ref: str
    person_id: str
    delivery_refs: frozenset[str] = frozenset()
    needs_rescan: bool = False
    owners_removed: int = 0
    blobs_deleted: int = 0
    blobs_kept: int = 0
    dlq_copies_deleted: int = 0
    dlq_copies_kept: int = 0
    next_seq: int = 1
    blob_failed: bool = False
    blob_error: Optional[str] = None
    custody_failed: bool = False
    custody_error: Optional[str] = None
    initial_done: asyncio.Event = None  # type: ignore[assignment]
    initial_reply: Optional[PersonDataDeleteReply] = None
    initial_error: Optional[Exception] = None
    continuation_task: Optional[asyncio.Task[None]] = None

    def __post_init__(self) -> None:
        if self.initial_done is None:
            self.initial_done = asyncio.Event()


def _short_message(text: str) -> str:
    cleaned = text.strip() or "Dead-letter operation failed."
    if len(cleaned) <= _SHORT_TEXT_MAX:
        return cleaned
    return cleaned[: _SHORT_TEXT_MAX - 3] + "..."


def _utc(moment: datetime) -> datetime:
    if moment.tzinfo is None:
        return moment.replace(tzinfo=timezone.utc)
    return moment.astimezone(timezone.utc)


def _ns_to_datetime(ts_ns: int) -> datetime:
    secs, rem_ns = divmod(ts_ns, 1_000_000_000)
    return datetime.fromtimestamp(secs, tz=timezone.utc).replace(microsecond=rem_ns // 1000)


def _notice_id_for_receipts(team_id: str, receipt_keys: Sequence[tuple[str, str]]) -> str:
    canonical = json.dumps([team_id, sorted(set(receipt_keys))], separators=(",", ":"))
    return f"p1_dlq:{hashlib.sha256(canonical.encode('utf-8')).hexdigest()}"[:120]


def _raw_copy_is_admin_notify(raw_bytes: bytes) -> bool:
    """Return whether a raw set-aside frame is an administrators ``person.notify`` (C36 loop guard).

    Never raises: the bytes are whatever a sender published, kept because they failed verification.
    ``ValueError`` covers text that does not decode, invalid JSON and a number with more digits than
    Python converts (a plain ``ValueError``, not ``JSONDecodeError``); ``RecursionError`` a document
    nested deeper than the parser follows. An error escaping here failed the whole notice batch, which
    was then delivered and failed again, so administrators heard of none of its messages.
    """

    try:
        parsed = json.loads(raw_bytes.decode("utf-8"))
    except (ValueError, TypeError, RecursionError):
        return False
    if not isinstance(parsed, Mapping) or parsed.get("kind") != "person.notify":
        return False
    body = parsed.get("body")
    if not isinstance(body, Mapping):
        return False
    recipient = body.get("recipient")
    return isinstance(recipient, Mapping) and recipient.get("type") == "administrators"


def _verified_item_kind(item: _VerifiedNoticeItem) -> str:
    if item.reason == "upgrade_old_format":
        if item.old_envelope is not None and item.old_envelope.message_class:
            return item.old_envelope.message_class
        return "old-format message"
    return item.claimed_kind or "an unreadable message"


def _verified_line_extras(item: _VerifiedNoticeItem, dlq_stream: str) -> list[str]:
    status_notes = {
        "missing": f"raw copy is missing from {dlq_stream}",
        "mismatch": "raw copy did not match the notice's size or SHA-256",
        "not_stored": "original message exceeded the frame limit so its bytes were not kept",
        "departed_deleted": "raw copy belonged to a departed person (a person who has left) and was deleted immediately",
    }
    note = status_notes.get(item.raw_status)
    if note is not None:
        return [note]
    if item.reason != "upgrade_old_format" or item.old_envelope is None:
        return []
    extras: list[str] = []
    if item.person_labels:
        extras.append(f"for {', '.join(item.person_labels)}")
    if item.old_envelope.task_id:
        extras.append(f"task {item.old_envelope.task_id}")
    if item.old_envelope.request_id:
        extras.append(f"request {item.old_envelope.request_id}")
    return extras


def _format_verified_line(item: _VerifiedNoticeItem, dlq_stream: str) -> str:
    kind = _verified_item_kind(item)
    reason_words = _REASON_WORDS.get(item.reason, item.reason)
    msg_id = f" ({item.claimed_message_id})" if item.claimed_message_id else ""
    pointer_part = f" at {item.pointer}" if item.pointer else ""
    release_part = f", set aside by {item.issuer_runtime} (release {item.release})"
    base = (
        f"- {kind}{msg_id} from {item.original_stream}#{item.original_stream_sequence} "
        f"({item.original_subject}): {reason_words}{pointer_part}{release_part}, "
        f"at {item.issued_at}; copy {item.copy_id}"
    )
    extras = _verified_line_extras(item, dlq_stream)
    return f"{base} ({'; '.join(extras)})." if extras else f"{base}."


def _truncate_notice_text(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    return text[: limit - 3] + "..."


def _format_invalid_line(item: _InvalidNoticeItem) -> str:
    if item.subject_valid:
        return (
            f"- invalid dead-letter notice from {item.subject_runtime} "
            f"(stream sequence {item.stream_seq}): refused as {item.refusal_code}; copy {item.copy_id}."
        )
    if item.display_runtime:
        return (
            f"- invalid dead-letter notice from {item.display_runtime} on an unexpected subject "
            f"(stream sequence {item.stream_seq}): refused as {item.refusal_code}; copy {item.copy_id}."
        )
    return (
        f"- invalid dead-letter notice on an unexpected subject "
        f"(stream sequence {item.stream_seq}): refused as {item.refusal_code}; copy {item.copy_id}."
    )


def _advice_for_batch(
    verified: Sequence[_VerifiedNoticeItem],
    invalid: Sequence[_InvalidNoticeItem],
) -> str:
    parts: list[str] = []
    if any(item.reason == "upgrade_old_format" for item in verified):
        parts.append(
            "Old-format messages from before the 0.10 upgrade could not run on the new protocol; "
            "ask the named person to send any needed request again."
        )
    if any(item.reason == "delivery_limit" for item in verified):
        parts.append(
            "Messages that ran out of deliveries were swept after no receiver finished handling them; "
            "check receiver logs for repeated crashes or errors."
        )
    if any(item.reason == "handler_failed" for item in verified):
        parts.append("Handling failed repeatedly; check receiver logs for the error.")
    if any(
        item.reason not in {"upgrade_old_format", "delivery_limit", "handler_failed", "upgrade_drain"}
        for item in verified
    ):
        parts.append(
            "Messages that failed verification usually come from an out-of-date or misconfigured host; "
            "run the same release and trust records everywhere."
        )
    if invalid:
        parts.append(
            "One or more notices in the dead-letter stream failed verification and were summarized by "
            "their subject and refusal code."
        )
    return " ".join(parts) or "Inspect the logs and the dead-letter stream to see why the messages were set aside."


def format_dlq_admin_notice(
    verified: Sequence[_VerifiedNoticeItem],
    invalid: Sequence[_InvalidNoticeItem],
    *,
    dlq_stream: str,
    waiting_after: int = 0,
) -> FormattedAdminNotice:
    """Build plain-language title and body for administrators reporting set-aside messages."""

    total = len(verified) + len(invalid)
    lines: list[str] = []
    for item in verified:
        if len(lines) >= LISTED_IN_NOTICE:
            break
        lines.append(_format_verified_line(item, dlq_stream))
    for inv in invalid:
        if len(lines) >= LISTED_IN_NOTICE:
            break
        lines.append(_format_invalid_line(inv))
    if total > LISTED_IN_NOTICE:
        lines.append(f"- and {total - LISTED_IN_NOTICE} more.")
    if waiting_after > 0:
        lines.append(f"- {waiting_after} more were set aside after these; the next notice lists them.")
    advice = _advice_for_batch(verified, invalid)
    text = (
        "\n".join(lines)
        + f"\n\n{advice} The messages are kept for up to {DLQ_RETENTION_DAYS} days in the NATS stream "
        f"{dlq_stream} for an operator to look at; nothing was sent to anyone in their place."
    )
    return FormattedAdminNotice(
        title=_truncate_notice_text(f"{total} message(s) could not be handled and were set aside", _INBOX_TITLE_MAX),
        text=_truncate_notice_text(text, _INBOX_SUMMARY_MAX),
    )


def _edge_notice_id(notice_id: str, edge_id: str, *, multi_edge: bool) -> str:
    clean = str(notice_id or "").strip()
    if not multi_edge:
        return clean[:_RECORD_ID_MAX]
    suffix = f":{edge_id}"
    return f"{clean[: _RECORD_ID_MAX - len(suffix)]}{suffix}"


class Protocol1AdminNoticeSender:
    """Send administrator dead-letter alerts as protocol 1 ``person.notify`` frames to gateway edges.

    Replaces the pre-step-6a ``LegacyNatsChatNoticeSender`` with durable protocol 1 outbox
    delivery carrying ``recipient: {"type": "administrators"}`` and zero chat fields.
    """

    def __init__(
        self,
        *,
        team_id: str,
        live_fn: Callable[[], Optional[LiveHost]],
        outbox_repository: Protocol1DurableOutboxRepository,
        edges_fn: Callable[[], Sequence[str]],
        outbox: Optional[Protocol1DurableOutbox] = None,
        owner_scope: Optional[str] = None,
        clock: Callable[[], datetime] = utc_now,
        logger: logging.Logger = _LOGGER,
    ) -> None:
        self._team_id = team_id
        self._live_fn = live_fn
        self._outbox_repository = outbox_repository
        self._edges_fn = edges_fn
        self._outbox = outbox
        self._owner_scope = owner_scope or f"team_services:{team_id}"
        self._clock = clock
        self._logger = logger

    def _get_outbox(self) -> Protocol1DurableOutbox:
        """Return the shared team-services ``Protocol1DurableOutbox`` (F17 / CON-3)."""

        if self._outbox is not None:
            return self._outbox

        def _js_provider() -> Any:
            live = self._live_fn()
            return None if live is None else jetstream_for_host(live)

        def _identity_provider() -> Any:
            live = self._live_fn()
            if live is None:
                raise RuntimeError(f"Team services LiveHost for {self._team_id!r} is unavailable.")
            return live.identity

        def _on_expired(entry: Any) -> None:
            self._logger.error(
                "Team services dead-letter administrator notice expired unsent in durable outbox. "
                "event=team_services_protocol1_outbox_expired team=%s kind=%s message_id=%s notice_id=%s",
                self._team_id,
                entry.kind,
                entry.message_id,
                entry.correlation.get("notice_id", "-"),
            )

        self._outbox = Protocol1DurableOutbox(
            self._outbox_repository,
            _js_provider,
            owner_scope=self._owner_scope,
            identity_provider=_identity_provider,
            on_expired=_on_expired,
            clock=self._clock,
            logger=self._logger,
        )
        return self._outbox

    @staticmethod
    def build_body(
        *,
        title: str,
        text: str,
        notice_id: str,
        reason: str,
    ) -> dict[str, Any]:
        combined = f"{title}\n\n{text}".strip()
        if len(combined) > _LONG_TEXT_MAX:
            combined = combined[: _LONG_TEXT_MAX - 3] + "..."
        clean_reason = str(reason or "").strip()
        reason_obj: dict[str, Any] = (
            {"source": "code", "code": clean_reason}
            if clean_reason in _NOTIFY_REASON_CODES
            else {"source": "agent", "note": _short_message(clean_reason or DEAD_LETTER_NOTICE_REASON)}
        )
        return {
            "notice_id": notice_id,
            "recipient": {"type": "administrators"},
            "text": combined,
            "urgency": "normal",
            "reason": reason_obj,
        }

    async def send_notice(self, *, title: str, text: str, notice_id: str, reason: str) -> bool:
        try:
            live = self._live_fn()
            if live is None:
                self._logger.error(
                    "Could not send the dead-letter administrator notice because LiveHost is unavailable. "
                    "event=protocol1_dlq_chat_failed team=%s notice_id=%s",
                    self._team_id,
                    notice_id,
                )
                return False
            edges = tuple(dict.fromkeys(str(edge).strip() for edge in self._edges_fn() if str(edge).strip()))
            if not edges:
                self._logger.error(
                    "Could not send the dead-letter administrator notice because no gateway edge is configured. "
                    "event=protocol1_dlq_chat_failed team=%s notice_id=%s",
                    self._team_id,
                    notice_id,
                )
                return False
            outbox = self._get_outbox()
            multi_edge = len(edges) > 1
            any_accepted = False
            for edge_id in edges:
                per_edge_id = _edge_notice_id(notice_id, edge_id, multi_edge=multi_edge)
                body = self.build_body(title=title, text=text, notice_id=per_edge_id, reason=reason)
                audience = {
                    "installation": live.identity.installation,
                    "team": self._team_id,
                    "target": "edge",
                    "id": edge_id,
                }
                result = await outbox.enqueue_and_publish(
                    kind="person.notify",
                    team=self._team_id,
                    body=body,
                    audience=audience,
                    correlation={"notice_id": per_edge_id, "edge_id": edge_id},
                    deduplicate_unsent=True,
                )
                if result.published:
                    any_accepted = True
                elif not result.expired:
                    # Durable enqueue succeeded (pending / retry_scheduled); treat as accepted so
                    # DeadLetterService remembers the send and does not insert duplicate rows on
                    # +WPI retries while the shared outbox drainer retries the saved frame (F17).
                    any_accepted = True
                    self._logger.error(
                        "Could not publish the dead-letter administrator notice immediately; kept in durable outbox. "
                        "event=protocol1_dlq_chat_failed team=%s notice_id=%s edge_id=%s status=%s",
                        self._team_id,
                        per_edge_id,
                        edge_id,
                        result.status,
                    )
                else:
                    self._logger.error(
                        "Dead-letter administrator notice expired before publication. "
                        "event=protocol1_dlq_chat_failed team=%s notice_id=%s edge_id=%s status=%s",
                        self._team_id,
                        per_edge_id,
                        edge_id,
                        result.status,
                    )
            return any_accepted
        except Exception:
            self._logger.error(
                "Could not send the dead-letter administrator notice to gateway edges. "
                "event=protocol1_dlq_chat_failed team=%s notice_id=%s",
                self._team_id,
                notice_id,
                exc_info=True,
            )
            return False


class DeadLetterService:
    """Team-services dead-letter notice watch, recovery scan, CRIT-1 sweep, and raw-copy upkeep."""

    def __init__(
        self,
        *,
        team_id: str,
        live_fn: Callable[[], Optional[LiveHost]],
        access_repository: AccessRepository,
        people: PeopleDirectory,
        chat_sender: Optional[ChatNoticeSender] = None,
        refresh_trust_fn: Optional[Callable[[], Any]] = None,
        clock: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
        logger: logging.Logger = _LOGGER,
        report_quiet_seconds: float = REPORT_QUIET_MINUTES * 60.0,
        fetch_timeout_seconds: float = 2.0,
        ack_wait_seconds: float = DEFAULT_NOTICE_ACK_WAIT_SECONDS,
        initial_retry_seconds: float = 1.0,
        max_retry_seconds: float = 30.0,
        orphan_grace_seconds: int = DEFAULT_ORPHAN_GRACE_SECONDS,
        receipt_retention_seconds: int = RECEIPT_RETENTION_SECONDS,
        scan_budget_seconds: float = DEFAULT_SCAN_BUDGET_SECONDS,
        near_expiry_margin_seconds: float = DEFAULT_NEAR_EXPIRY_MARGIN_SECONDS,
        api_timeout_seconds: float = 5.0,
    ) -> None:
        self._team_id = team_id
        self._dlq_stream = dlq_stream_name(team_id)
        self._consumer_name = dlq_notice_consumer_name(team_id)
        self._live_fn = live_fn
        self._access = access_repository
        self._people = people
        self._chat_sender = chat_sender
        self._refresh_trust_fn = refresh_trust_fn
        self._clock = clock
        self._logger = logger
        self._report_quiet_seconds = max(0.0, float(report_quiet_seconds))
        self._fetch_timeout_seconds = max(0.05, float(fetch_timeout_seconds))
        self._ack_wait_seconds = max(0.05, float(ack_wait_seconds))
        self._initial_retry_seconds = max(0.01, float(initial_retry_seconds))
        self._max_retry_seconds = max(self._initial_retry_seconds, float(max_retry_seconds))
        self._orphan_grace_seconds = max(0, int(orphan_grace_seconds))
        self._receipt_retention_seconds = max(DLQ_MAX_AGE_SECONDS, int(receipt_retention_seconds))
        self._scan_budget_seconds = max(0.0, float(scan_budget_seconds))
        self._near_expiry_margin_seconds = max(0.0, float(near_expiry_margin_seconds))
        self._api_timeout_seconds = max(0.2, float(api_timeout_seconds))
        self._advisory_watch = DeliveryAdvisoryWatch(
            team=team_id,
            consumer=dlq_advisory_team_consumer_name(team_id),
            live_fn=live_fn,
            allowed_streams_fn=self.sweep_stream_names,
            fetch_timeout_seconds=self._fetch_timeout_seconds,
            ack_wait_seconds=self._ack_wait_seconds,
            initial_retry_seconds=self._initial_retry_seconds,
            max_retry_seconds=self._max_retry_seconds,
            api_timeout_seconds=self._api_timeout_seconds,
            logger=logger,
        )

        self._last_reported_at: Optional[datetime] = None
        self._logged_stranded: set[tuple[str, int]] = set()
        self._missing_consumer_logged = False
        self._pull_sub: Any = None
        self._pause_until: float = 0.0
        # C20 & C23: bounded incremental raw-copy scan state (skip confirmed-paired copies unless departed set changes;
        # track in-progress departed re-walk targets so budget-paused passes resume instead of restarting at first_seq).
        self._raw_scan_stream_created: str = ""
        self._orphan_confirmed_seq: int = 0
        self._raw_scan_resume_seq: Optional[int] = None
        self._raw_scan_saw_young: bool = False
        self._last_departed_targets: Optional[tuple[frozenset[str], frozenset[str], frozenset[str]]] = None
        self._departed_rewalk_targets: Optional[tuple[frozenset[str], frozenset[str], frozenset[str]]] = None
        # C22: bounded in-memory set of notice ids already sent to chat while awaiting Inbox store recovery.
        self._chat_sent_notice_ids: dict[str, None] = {}

    @property
    def team_id(self) -> str:
        return self._team_id

    @property
    def dlq_stream(self) -> str:
        return self._dlq_stream

    def _require_live(self) -> LiveHost:
        live = self._live_fn()
        if live is None:
            raise RuntimeError("Team services LiveHost is not started yet.")
        return live

    def _dlq_receiver(self, live: LiveHost) -> Receiver:
        return Receiver(
            installation=live.identity.installation,
            team=self._team_id,
            target="team_services",
            id=self._team_id,
            runtime=live.identity.runtime,
        )

    def _people_directory_snapshot(
        self,
    ) -> tuple[frozenset[str], frozenset[str], frozenset[str], dict[str, PersonNow]]:
        by_id = self._people.people()
        refs = frozenset(
            person.person_ref
            for person in by_id.values()
            if person.standing in _DEPARTED_STANDINGS and person.person_ref
        )
        ids = frozenset(
            person.person_id
            for person in by_id.values()
            if person.standing in _DEPARTED_STANDINGS and person.person_id
        )
        delivery_refs = (
            self._access.list_departed_delivery_refs(self._team_id, person_ids=ids)
            if ids
            else frozenset()
        )
        return refs, ids, delivery_refs, by_id

    def _departed_person_targets(self) -> tuple[frozenset[str], frozenset[str], frozenset[str]]:
        refs, ids, delivery_refs, _ = self._people_directory_snapshot()
        return refs, ids, delivery_refs

    def sweep_stream_names(self, live: LiveHost) -> tuple[str, ...]:
        """Team work streams swept by ``team_services`` (never ``UA1_TEAM_WORK_<team>``)."""

        partition_count = int(getattr(live.trust.store, "partition_count", DEFAULT_PARTITION_COUNT))
        parts = tuple(f"UA1_PART_{self._team_id}~{idx}" for idx in range(partition_count))
        return (
            *parts,
            f"UA1_POOL_WORK_{self._team_id}",
            edge_stream_name(contract_transport(), self._team_id),
        )

    # -- lifecycle hooks -----------------------------------------------------------------------

    async def maintain(self) -> DeadLetterMaintenanceReport:
        """Periodic upkeep: raw-copy scan (departed/orphan), CRIT-1 sweep, notice recovery, and receipt pruning.

        Each step is isolated so an error in one step never skips departed-person raw-copy deletion
        or receipt pruning (F4/FA-3).
        """

        try:
            raw_scan = await self.scan_raw_copies()
        except Exception as exc:
            self._logger.exception(
                "Dead-letter raw-copy maintenance step failed; continuing remaining upkeep steps. "
                "event=protocol1_dlq_maintain_step_failed team=%s step=raw_copy_scan error_type=%s error=%s",
                self._team_id,
                type(exc).__name__,
                exc,
            )
            raw_scan = RawCopyScanReport(0, 0, 0)

        try:
            sweep = await self.sweep_work_streams()
        except Exception as exc:
            self._logger.exception(
                "Dead-letter work-stream sweep step failed; continuing remaining upkeep steps. "
                "event=protocol1_dlq_maintain_step_failed team=%s step=sweep_work_streams error_type=%s error=%s",
                self._team_id,
                type(exc).__name__,
                exc,
            )
            sweep = SweepSummary(0, 0, 0, False, 0.0, streams_failed=1)

        try:
            recovered = await self.recover_exhausted_notices()
        except Exception as exc:
            self._logger.exception(
                "Dead-letter notice recovery step failed; continuing remaining upkeep steps. "
                "event=protocol1_dlq_maintain_step_failed team=%s step=recover_exhausted_notices error_type=%s error=%s",
                self._team_id,
                type(exc).__name__,
                exc,
            )
            recovered = 0

        try:
            cutoff = _utc(self._clock()) - timedelta(seconds=self._receipt_retention_seconds)
            pruned = await asyncio.to_thread(
                self._access.prune_dlq_reported_notices, self._team_id, before_utc=cutoff
            )
            active_ids = [
                pid
                for pid, person in (await asyncio.to_thread(self._people.people)).items()
                if person.standing not in _DEPARTED_STANDINGS
            ]
            await asyncio.to_thread(
                self._access.prune_departed_delivery_refs,
                self._team_id,
                before_utc=cutoff,
                active_person_ids=active_ids,
            )
        except Exception as exc:
            self._logger.exception(
                "Dead-letter receipt pruning step failed. "
                "event=protocol1_dlq_maintain_step_failed team=%s step=prune_receipts error_type=%s error=%s",
                self._team_id,
                type(exc).__name__,
                exc,
            )
            pruned = 0

        return DeadLetterMaintenanceReport(
            sweep=sweep,
            recovered_notices=recovered,
            raw_scan=raw_scan,
            receipts_pruned=pruned,
        )

    async def poll_advisories_once(self, *, stop: Optional[asyncio.Event] = None) -> int:
        """Pull captured ``MAX_DELIVERIES`` advisories from ``adv_team~<team>`` and set aside each stored message."""

        return await self._advisory_watch.poll_once(stop=stop)

    async def run(self, stop: asyncio.Event) -> None:
        """Run the ``dlq~<team>`` notice watch and ``adv_team~<team>`` advisory watch concurrently until ``stop`` fires."""

        await asyncio.gather(
            self._run_notice_watch(stop),
            self._advisory_watch.run(stop),
        )

    async def _run_notice_watch(self, stop: asyncio.Event) -> None:
        """Run the ``dlq~<team>`` notice watch continuously until ``stop`` fires."""

        try:
            await self._watch_notices(stop)
        finally:
            await self._end_pull_subscription()

    async def _end_pull_subscription(self) -> None:
        subscription, self._pull_sub = self._pull_sub, None
        await end_pull_subscription(subscription)

    async def _watch_notices(self, stop: asyncio.Event) -> None:
        while not stop.is_set():
            wait_seconds = self._next_poll_delay_seconds()
            if wait_seconds > 0:
                if await self._wait_stop(stop, wait_seconds):
                    return
                continue
            try:
                await self.poll_notices_once(stop=stop)
            except asyncio.CancelledError:
                raise
            except Exception:
                self._logger.exception(
                    "Dead-letter notice watch pass failed; retrying shortly. "
                    "event=protocol1_dlq_watch_failed team=%s",
                    self._team_id,
                )
                await self._end_pull_subscription()
                if await self._wait_stop(stop, min(5.0, self._max_retry_seconds)):
                    return

    def _next_poll_delay_seconds(self) -> float:
        now_mono = time.monotonic()
        if self._pause_until > now_mono:
            return self._pause_until - now_mono
        if self._last_reported_at is not None and self._report_quiet_seconds > 0:
            elapsed = (_utc(self._clock()) - self._last_reported_at).total_seconds()
            remaining = self._report_quiet_seconds - elapsed
            if remaining > 0:
                return min(remaining, 5.0)
        return 0.0

    @staticmethod
    async def _wait_stop(stop: asyncio.Event, timeout: float) -> bool:
        if stop.is_set():
            return True
        try:
            await asyncio.wait_for(stop.wait(), timeout=timeout)
            return True
        except asyncio.TimeoutError:
            return stop.is_set()

    # -- notice watch (A5, C02, C03, C04, C05) -------------------------------------------------

    async def _ensure_pull_subscription(self, live: LiveHost) -> Any:
        if self._pull_sub is not None:
            return self._pull_sub
        try:
            self._pull_sub = await bind_dlq_notice_consumer(
                live.nc, stream=self._dlq_stream, consumer=self._consumer_name
            )
            self._missing_consumer_logged = False
            return self._pull_sub
        except NotFoundError:
            if not self._missing_consumer_logged:
                self._logger.info(
                    "Dead-letter notice consumer is not created yet; waiting for topology setup. "
                    "event=protocol1_dlq_consumer_missing stream=%s consumer=%s",
                    self._dlq_stream,
                    self._consumer_name,
                )
                self._missing_consumer_logged = True
            return None

    async def poll_notices_once(self, *, stop: Optional[asyncio.Event] = None) -> int:
        """Pull up to ``WATCH_BATCH`` notices from ``dlq~<team>``, verify, report, and ack."""

        live = self._require_live()
        sub = await self._ensure_pull_subscription(live)
        if sub is None:
            self._pause_until = time.monotonic() + min(5.0, self._max_retry_seconds)
            return 0
        try:
            messages = await sub.fetch(WATCH_BATCH, timeout=self._fetch_timeout_seconds)
        except (NatsTimeoutError, TimeoutError, asyncio.TimeoutError):
            return 0
        if not messages:
            return 0
        return await self.process_delivered_notices(messages, stop=stop)

    async def _pause_for_stale_revocations(self) -> None:
        if self._refresh_trust_fn is not None:
            with contextlib.suppress(Exception):
                await self._refresh_trust_fn()
        self._pause_until = time.monotonic() + min(5.0, self._max_retry_seconds)

    async def process_delivered_notices(
        self,
        messages: Sequence[Any],
        *,
        stop: Optional[asyncio.Event] = None,
    ) -> int:
        """Process one batch of delivered ``dlq~<team>`` messages (also callable directly in tests)."""

        if not messages:
            return 0
        live = self._require_live()
        now = _utc(self._clock())
        receiver = self._dlq_receiver(live)
        departed_refs, departed_ids, departed_delivery_refs, people_by_id = await asyncio.to_thread(
            self._people_directory_snapshot
        )

        verified_items: list[_VerifiedNoticeItem] = []
        invalid_items: list[_InvalidNoticeItem] = []
        ackable_messages: list[Any] = []

        for msg in messages:
            if stop is not None and stop.is_set():
                break
            outcome = await self._inspect_delivered_notice(
                live,
                msg,
                receiver=receiver,
                now=now,
                departed_refs=departed_refs,
                departed_ids=departed_ids,
                departed_delivery_refs=departed_delivery_refs,
                people_by_id=people_by_id,
            )
            if outcome == "pause":
                await self._pause_for_stale_revocations()
                break
            if outcome == "nak_peer":
                continue
            ackable_messages.append(msg)
            self._append_notice_outcome(outcome, verified_items, invalid_items)

        if not ackable_messages:
            return 0
        waiting_after = int(getattr(getattr(ackable_messages[-1], "metadata", None), "num_pending", 0) or 0)
        return await self._report_and_ack_batch(
            verified_items, invalid_items, ackable_messages=ackable_messages, waiting_after=waiting_after, stop=stop
        )

    @staticmethod
    def _append_notice_outcome(
        outcome: _VerifiedNoticeItem | _InvalidNoticeItem | str,
        verified_items: list[_VerifiedNoticeItem],
        invalid_items: list[_InvalidNoticeItem],
    ) -> None:
        if isinstance(outcome, _VerifiedNoticeItem):
            verified_items.append(outcome)
        elif isinstance(outcome, _InvalidNoticeItem):
            invalid_items.append(outcome)

    async def _inspect_delivered_notice(
        self,
        live: LiveHost,
        msg: Any,
        *,
        receiver: Receiver,
        now: datetime,
        departed_refs: frozenset[str],
        departed_ids: frozenset[str],
        departed_delivery_refs: frozenset[str],
        people_by_id: Mapping[str, PersonNow],
    ) -> _VerifiedNoticeItem | _InvalidNoticeItem | str:
        raw_bytes = bytes(msg.data)
        subject = str(msg.subject)
        headers = answer_headers(msg)
        stream_seq = int(getattr(getattr(getattr(msg, "metadata", None), "sequence", None), "stream", 0) or 0)
        stored_at = _ns_to_datetime(message_stored_timestamp_ns(msg))
        try:
            verified = await live.verify(
                raw_bytes,
                receiver=receiver,
                arrived_on=subject,
                now=now,
                replay=lambda _key: None,
                headers=headers,
                stored_at=stored_at,
            )
        except FrameRefused as refused:
            action = classify_durable_refusal(
                refused, own_installation=live.identity.installation, raw_bytes=raw_bytes
            )
            if action is DurableRefusalAction.PAUSE_PULL:
                self._logger.warning(
                    "Pausing dead-letter notice watch because own-installation revocations are not current. "
                    "event=protocol1_dlq_watch_revocations_stale stream=%s seq=%s",
                    self._dlq_stream,
                    stream_seq,
                )
                return "pause"
            if action is DurableRefusalAction.NAK_DELAY:
                await msg.nak(delay=PEER_REVOCATIONS_NAK_DELAY_SECONDS)
                return "nak_peer"
            return self._invalid_item_from_refusal(subject, raw_bytes, stream_seq, refused.code)

        if verified.frame.kind != "dlq.notice":
            return self._invalid_item_from_refusal(subject, raw_bytes, stream_seq, "unknown_kind")

        return await self._inspect_verified_notice(
            live,
            verified,
            departed_refs=departed_refs,
            departed_ids=departed_ids,
            departed_delivery_refs=departed_delivery_refs,
            people_by_id=people_by_id,
        )

    def _validated_subject_runtime(self, subject: str) -> Optional[str]:
        """Return token 3 (runtime) of an unparsable subject only if the prefix matches and it fits RuntimeId (SEC-2)."""

        parts = subject.split(".")
        if len(parts) < 4 or parts[0] != "ua" or parts[1] != "v1" or parts[2] != self._team_id:
            return None
        try:
            return str(_RUNTIME_ID_ADAPTER.validate_python(parts[3]))
        except ValidationError:
            return None

    def _invalid_item_from_refusal(
        self, subject: str, raw_bytes: bytes, stream_seq: int, refusal_code: str
    ) -> _InvalidNoticeItem:
        parsed = parse_dlq_notice_subject(subject, self._team_id)
        if parsed is not None:
            runtime, copy_id = parsed
            subject_valid = True
            display_runtime: Optional[str] = runtime
        else:
            runtime = "_invalid_subject"
            copy_id = hashlib.sha256(f"{subject}\x00".encode("utf-8") + raw_bytes).hexdigest()
            subject_valid = False
            display_runtime = self._validated_subject_runtime(subject)
        self._logger.warning(
            "Dead-letter notice failed verification; summarizing for administrators and recording receipt. "
            "event=protocol1_dlq_invalid_notice stream=%s seq=%s subject=%s runtime=%s copy_id=%s refusal=%s",
            self._dlq_stream,
            stream_seq,
            subject[:200],
            runtime,
            copy_id,
            refusal_code,
        )
        return _InvalidNoticeItem(
            subject_runtime=runtime,
            copy_id=copy_id,
            refusal_code=refusal_code,
            subject=subject,
            stream_seq=stream_seq,
            subject_valid=subject_valid,
            display_runtime=display_runtime,
        )

    def _display_original_subject(self, original_subject: str, *, reason: str, issuer_runtime: str) -> str:
        """Check that a protocol 1 notice's ``original.subject`` carries this team's prefix (CRIT-2)."""

        if reason == "upgrade_old_format":
            return original_subject
        if original_subject.startswith(f"ua.v1.{self._team_id}."):
            return original_subject
        if issuer_runtime == AUTHORITY_RUNTIME and original_subject.startswith(f"ua.v1.{INSTALLATION_SCOPE}."):
            return original_subject
        return "an unexpected subject"

    @staticmethod
    def _resolve_old_envelope_person_labels(
        person_ids: frozenset[str],
        *,
        departed_ids: frozenset[str],
        people_by_id: Mapping[str, PersonNow],
    ) -> tuple[str, ...]:
        """Map legacy envelope person ids to PeopleDirectory display names or safe fallback labels (SEC-3, GR-5)."""

        labels: list[str] = []
        for pid in sorted(person_ids):
            person = people_by_id.get(pid)
            if person is None:
                label = "a person who has left" if pid in departed_ids else "a person not in the team's records"
            elif person.standing in _DEPARTED_STANDINGS or pid in departed_ids:
                label = "a person who has left"
            else:
                label = person.display_name or person.person_id
            if label not in labels:
                labels.append(label)
        return tuple(labels)

    async def _inspect_verified_notice(
        self,
        live: LiveHost,
        verified: VerifiedFrame,
        *,
        departed_refs: frozenset[str],
        departed_ids: frozenset[str],
        departed_delivery_refs: frozenset[str] = frozenset(),
        people_by_id: Mapping[str, PersonNow],
    ) -> _VerifiedNoticeItem:
        body = verified.require_body(DlqNoticeBody)
        issuer_runtime = str(verified.frame.issuer.runtime)
        copy_id = str(body.copy_id)
        reason = str(body.reason)
        original = body.original
        raw_info = body.raw
        claimed = wire_optional(body.claimed)

        raw_stored = bool(raw_info.stored)
        raw_size = int(raw_info.size)
        raw_sha256 = str(raw_info.sha256)
        raw_status = "not_stored"
        old_envelope: Optional[OldEnvelopeSummary] = None
        is_admin_notify = False

        if raw_stored:
            raw_status, old_envelope, is_admin_notify = await self._verify_raw_copy(
                live.nc,
                issuer_runtime=issuer_runtime,
                copy_id=copy_id,
                reason=reason,
                expected_size=raw_size,
                expected_sha256=raw_sha256,
                departed_refs=departed_refs,
                departed_ids=departed_ids,
                departed_delivery_refs=departed_delivery_refs,
            )

        person_labels: tuple[str, ...] = ()
        if reason == "upgrade_old_format" and old_envelope is not None and old_envelope.person_ids:
            person_labels = self._resolve_old_envelope_person_labels(
                old_envelope.person_ids, departed_ids=departed_ids, people_by_id=people_by_id
            )

        displayed_subject = self._display_original_subject(
            str(original.subject), reason=reason, issuer_runtime=issuer_runtime
        )

        claimed_kind = wire_optional(claimed.kind) if claimed is not None else None
        claimed_message_id = wire_optional(claimed.message_id) if claimed is not None else None
        pointer = wire_optional(body.pointer)
        return _VerifiedNoticeItem(
            issuer_runtime=issuer_runtime,
            copy_id=copy_id,
            reason=reason,
            original_subject=displayed_subject,
            original_stream=str(original.stream),
            original_stream_sequence=int(original.stream_sequence),
            deliveries=int(original.deliveries),
            release=str(body.release),
            issued_at=str(verified.frame.issued_at),
            claimed_kind=str(claimed_kind) if claimed_kind is not None else None,
            claimed_message_id=str(claimed_message_id) if claimed_message_id is not None else None,
            pointer=str(pointer) if pointer is not None else None,
            raw_stored=raw_stored,
            raw_size=raw_size,
            raw_status=raw_status,
            raw_sha256=raw_sha256,
            old_envelope=old_envelope,
            person_labels=person_labels,
            is_admin_notify=is_admin_notify,
        )

    async def _verify_raw_copy(
        self,
        nc: Any,
        *,
        issuer_runtime: str,
        copy_id: str,
        reason: str,
        expected_size: int,
        expected_sha256: str,
        departed_refs: frozenset[str],
        departed_ids: frozenset[str],
        departed_delivery_refs: frozenset[str] = frozenset(),
    ) -> tuple[str, Optional[OldEnvelopeSummary], bool]:
        raw_subj = dlq_raw_subject(self._team_id, issuer_runtime, copy_id)
        stored = await get_stream_message(
            nc, self._dlq_stream, last_by_subj=raw_subj, timeout=self._api_timeout_seconds
        )
        if stored is None:
            return "missing", None, False

        # C04/F9: Check departed standing immediately when fetching any raw copy; delete straight away
        # and never surface departed upgrade_old_format prompt text in administrator notices.
        if (departed_refs or departed_ids or departed_delivery_refs) and raw_copy_names_person(
            stored.data,
            person_refs=departed_refs,
            person_ids=departed_ids,
            delivery_refs=departed_delivery_refs,
        ):
            await delete_stream_message(nc, self._dlq_stream, stored.seq, timeout=self._api_timeout_seconds)
            self._logger.info(
                "Deleted raw dead-letter copy naming a departed person during notice watch. "
                "event=protocol1_dlq_departed_copy_deleted_on_watch stream=%s seq=%s runtime=%s copy_id=%s",
                self._dlq_stream,
                stored.seq,
                issuer_runtime,
                copy_id,
            )
            return "departed_deleted", None, False

        actual_sha = b64url(hashlib.sha256(stored.data).digest())
        if len(stored.data) != expected_size or actual_sha != expected_sha256:
            return "mismatch", None, False

        if reason == "upgrade_old_format":
            return "ok", extract_old_envelope_summary(stored.data), False
        return "ok", None, _raw_copy_is_admin_notify(stored.data)

    async def _dedupe_and_filter_batch(
        self,
        verified_items: Sequence[_VerifiedNoticeItem],
        invalid_items: Sequence[_InvalidNoticeItem],
    ) -> tuple[
        list[_VerifiedNoticeItem],
        list[_InvalidNoticeItem],
        dict[tuple[str, str], tuple[str, int, str]],
        list[tuple[str, str]],
        list[tuple[str, str, str]],
    ]:
        """Filter already-reported copies and deduplicate cross-runtime originals within a batch and against DB (C02, F2)."""

        candidate_keys = [
            *((item.issuer_runtime, item.copy_id) for item in verified_items),
            *((item.subject_runtime, item.copy_id) for item in invalid_items),
        ]
        already_reported = await asyncio.to_thread(
            self._access.dlq_reported_copy_keys, self._team_id, candidate_keys
        )
        candidate_originals = [
            (item.original_stream, item.original_stream_sequence, item.raw_sha256)
            for item in verified_items
            if item.raw_sha256 and (item.issuer_runtime, item.copy_id) not in already_reported
        ]
        reported_originals = (
            await asyncio.to_thread(self._access.dlq_reported_original_keys, self._team_id, candidate_originals)
            if candidate_originals
            else {}
        )

        fresh_verified: list[_VerifiedNoticeItem] = []
        fresh_invalid: list[_InvalidNoticeItem] = []
        original_keys_map: dict[tuple[str, str], tuple[str, int, str]] = {}
        batch_aliases: list[tuple[str, str]] = []
        db_duplicate_aliases: list[tuple[str, str, str]] = []
        seen_copy_keys: set[tuple[str, str]] = set()
        seen_originals: set[tuple[str, int, str]] = set()

        for item in verified_items:
            copy_key = (item.issuer_runtime, item.copy_id)
            if copy_key in already_reported or copy_key in seen_copy_keys:
                continue
            seen_copy_keys.add(copy_key)
            orig_key = (item.original_stream, item.original_stream_sequence, item.raw_sha256)
            if item.raw_sha256:
                existing_notice_id = reported_originals.get(orig_key)
                if existing_notice_id is not None:
                    db_duplicate_aliases.append((item.issuer_runtime, item.copy_id, existing_notice_id))
                    continue
                if orig_key in seen_originals:
                    batch_aliases.append(copy_key)
                    continue
                seen_originals.add(orig_key)
                original_keys_map[copy_key] = orig_key
            fresh_verified.append(item)

        for inv in invalid_items:
            copy_key = (inv.subject_runtime, inv.copy_id)
            if copy_key in already_reported or copy_key in seen_copy_keys:
                continue
            seen_copy_keys.add(copy_key)
            fresh_invalid.append(inv)

        return fresh_verified, fresh_invalid, original_keys_map, batch_aliases, db_duplicate_aliases

    async def _record_db_duplicate_aliases(self, aliases: Sequence[tuple[str, str, str]]) -> None:
        if not aliases:
            return
        try:
            await asyncio.to_thread(
                self._access.record_dlq_copy_aliases,
                self._team_id,
                aliases,
                reported_at_utc=_utc(self._clock()),
            )
        except Exception:
            self._logger.warning(
                "Could not store duplicate copy-id alias receipts; recovery will deduplicate by original key. "
                "event=protocol1_dlq_duplicate_alias_store_failed team=%s count=%s",
                self._team_id,
                len(aliases),
                exc_info=True,
            )

    async def _delete_raw_copy_best_effort(self, issuer_runtime: str, copy_id: str) -> None:
        live = self._live_fn()
        if live is None:
            return
        with contextlib.suppress(Exception):
            raw_subj = dlq_raw_subject(self._team_id, issuer_runtime, copy_id)
            stored = await get_stream_message(
                live.nc, self._dlq_stream, last_by_subj=raw_subj, timeout=self._api_timeout_seconds
            )
            if stored is not None:
                await delete_stream_message(
                    live.nc, self._dlq_stream, stored.seq, timeout=self._api_timeout_seconds
                )

    async def _refresh_verified_item_for_delivery(
        self,
        item: _VerifiedNoticeItem,
        *,
        departed_ids: frozenset[str],
        people_by_id: Mapping[str, PersonNow],
    ) -> _VerifiedNoticeItem:
        if item.reason != "upgrade_old_format" or item.old_envelope is None or not item.old_envelope.person_ids:
            return item
        if item.raw_status == "ok" and (item.old_envelope.person_ids & departed_ids):
            await self._delete_raw_copy_best_effort(item.issuer_runtime, item.copy_id)
            return replace(item, raw_status="departed_deleted", old_envelope=None, person_labels=())
        labels = self._resolve_old_envelope_person_labels(
            item.old_envelope.person_ids, departed_ids=departed_ids, people_by_id=people_by_id
        )
        return replace(item, person_labels=labels)

    async def _refresh_verified_items_for_delivery(
        self, verified_items: Sequence[_VerifiedNoticeItem]
    ) -> list[_VerifiedNoticeItem]:
        """Re-read departed standing before rendering a notice so a held batch never names a newly departed person (CON-3)."""

        has_old_people = any(
            item.reason == "upgrade_old_format" and item.old_envelope is not None and item.old_envelope.person_ids
            for item in verified_items
        )
        if not has_old_people:
            return list(verified_items)

        _, departed_ids, _, people_by_id = await asyncio.to_thread(self._people_directory_snapshot)
        return [
            await self._refresh_verified_item_for_delivery(
                item, departed_ids=departed_ids, people_by_id=people_by_id
            )
            for item in verified_items
        ]

    async def _report_and_ack_batch(
        self,
        verified_items: Sequence[_VerifiedNoticeItem],
        invalid_items: Sequence[_InvalidNoticeItem],
        *,
        ackable_messages: Sequence[Any],
        waiting_after: int,
        stop: Optional[asyncio.Event],
    ) -> int:
        # C02 & F2: Filter out any copy already recorded by copy key or by (original.stream, seq, raw.sha256),
        # and deduplicate cross-runtime duplicates within the same fetched batch before alerting.
        (
            fresh_verified,
            fresh_invalid,
            original_keys_map,
            batch_aliases,
            db_duplicate_aliases,
        ) = await self._dedupe_and_filter_batch(verified_items, invalid_items)
        await self._record_db_duplicate_aliases(db_duplicate_aliases)
        if not fresh_verified and not fresh_invalid:
            for msg in ackable_messages:
                await msg.ack()
            return 0

        receipt_keys = [
            *((item.issuer_runtime, item.copy_id) for item in fresh_verified),
            *((item.subject_runtime, item.copy_id) for item in fresh_invalid),
        ]
        notice_id = _notice_id_for_receipts(self._team_id, receipt_keys)

        delivered = await self._deliver_holding_on_outage(
            ackable_messages=ackable_messages,
            notice_id=notice_id,
            verified_items=fresh_verified,
            invalid_items=fresh_invalid,
            waiting_after=waiting_after,
            receipt_keys=receipt_keys,
            original_keys=original_keys_map,
            alias_receipts=batch_aliases,
            stop=stop,
        )
        if not delivered:
            return 0

        for msg in ackable_messages:
            await msg.ack()
        self._last_reported_at = _utc(self._clock())
        self._logger.warning(
            "Told administrators about protocol 1 set-aside messages. "
            "event=protocol1_dlq_notices_reported team=%s notice_id=%s count=%s invalid=%s",
            self._team_id,
            notice_id,
            len(fresh_verified) + len(fresh_invalid),
            len(fresh_invalid),
        )
        return len(fresh_verified) + len(fresh_invalid)

    def _remember_chat_sent(self, notice_id: str) -> None:
        self._chat_sent_notice_ids[notice_id] = None
        if len(self._chat_sent_notice_ids) > _MAX_CHAT_SENT_CACHE:
            oldest = next(iter(self._chat_sent_notice_ids))
            self._chat_sent_notice_ids.pop(oldest, None)

    def _forget_chat_sent(self, notice_id: str) -> None:
        self._chat_sent_notice_ids.pop(notice_id, None)

    async def _maybe_send_batch_chat_notice(
        self,
        *,
        notice_id: str,
        formatted: FormattedAdminNotice,
        current_verified: Sequence[_VerifiedNoticeItem],
        invalid_items: Sequence[_InvalidNoticeItem],
        inbox_ok: bool,
        inbox_created: bool,
    ) -> None:
        """Send a chat copy unless every set-aside item is already an administrator ``person.notify`` (C36)."""

        admin_notify_only = (
            not invalid_items
            and bool(current_verified)
            and all(item.is_admin_notify for item in current_verified)
        )
        if admin_notify_only:
            if inbox_ok and inbox_created:
                self._logger.warning(
                    "Suppressed chat alert for a set-aside batch containing only administrator "
                    "person.notify frames (kept in the administrators' Inbox only). "
                    "event=protocol1_dlq_admin_notify_chat_suppressed team=%s notice_id=%s count=%d",
                    self._team_id,
                    notice_id,
                    len(current_verified),
                )
            return
        chat_sender = self._chat_sender
        if (
            chat_sender is None
            or notice_id in self._chat_sent_notice_ids
            or (inbox_ok and not inbox_created)
        ):
            return
        chat_ok = await chat_sender.send_notice(
            title=formatted.title,
            text=formatted.text,
            notice_id=notice_id,
            reason=DEAD_LETTER_NOTICE_REASON,
        )
        if chat_ok:
            self._remember_chat_sent(notice_id)

    async def _deliver_holding_on_outage(
        self,
        *,
        ackable_messages: Sequence[Any],
        notice_id: str,
        verified_items: Sequence[_VerifiedNoticeItem],
        invalid_items: Sequence[_InvalidNoticeItem],
        waiting_after: int = 0,
        receipt_keys: Sequence[tuple[str, str]],
        original_keys: Mapping[tuple[str, str], tuple[str, int, str]] | None = None,
        alias_receipts: Sequence[tuple[str, str]] = (),
        stop: Optional[asyncio.Event],
    ) -> bool:
        async def attempt_deliver() -> bool:
            now = _utc(self._clock())
            # CON-3: Rebuild departed standing and notice text on each delivery attempt so a held batch
            # never surfaces a person who departed during an Inbox outage.
            current_verified = await self._refresh_verified_items_for_delivery(verified_items)
            formatted = format_dlq_admin_notice(
                current_verified, invalid_items, dlq_stream=self._dlq_stream, waiting_after=waiting_after
            )
            inbox_ok, inbox_created = await self._try_store_inbox_with_receipts(
                notice_id,
                formatted,
                receipt_keys,
                now,
                original_keys=original_keys,
                alias_receipts=alias_receipts,
            )
            await self._maybe_send_batch_chat_notice(
                notice_id=notice_id,
                formatted=formatted,
                current_verified=current_verified,
                invalid_items=invalid_items,
                inbox_ok=inbox_ok,
                inbox_created=inbox_created,
            )
            if not inbox_ok:
                # C22: Keep holding until Inbox + receipts commit so recovery scan cannot duplicate chat alerts.
                raise _ReportingUnavailableError(
                    f"Inbox notice and receipt store failed for {notice_id}"
                )
            self._forget_chat_sent(notice_id)
            return True

        def log_holding(exc: Exception) -> None:
            self._logger.error(
                "Could not tell administrators about set-aside messages; holding batch with +WPI until reporting recovers. "
                "event=protocol1_dlq_watch_reporting_holding team=%s notice_id=%s count=%s error=%s",
                self._team_id,
                notice_id,
                len(receipt_keys),
                exc,
            )

        if not ackable_messages:
            # Recovery scan path has no JetStream delivery handle to send +WPI on; try once and let next pass retry.
            try:
                return await attempt_deliver()
            except _ReportingUnavailableError as exc:
                log_holding(exc)
                return False

        outcome = await hold_with_in_progress(
            lambda: ackable_messages,
            attempt_deliver,
            ack_wait_seconds=self._ack_wait_seconds,
            initial_retry_seconds=self._initial_retry_seconds,
            max_retry_seconds=self._max_retry_seconds,
            retryable=lambda exc: isinstance(exc, _ReportingUnavailableError),
            on_first_failure=log_holding,
            stop=stop,
            logger=self._logger,
        )
        return bool(outcome)

    async def _try_store_inbox_with_receipts(
        self,
        notice_id: str,
        formatted: FormattedAdminNotice,
        receipt_keys: Sequence[tuple[str, str]],
        now: datetime,
        *,
        original_keys: Mapping[tuple[str, str], tuple[str, int, str]] | None = None,
        alias_receipts: Sequence[tuple[str, str]] = (),
    ) -> tuple[bool, bool]:
        notice = AccessNoticeV1(
            notice_id=notice_id[:120],
            team_id=self._team_id,
            kind=AccessNoticeKind.MESSAGES_SET_ASIDE,
            recipient_roles=(PERSON_ROLE_ADMIN,),
            title=formatted.title[:_INBOX_TITLE_MAX],
            summary=formatted.text[:_INBOX_SUMMARY_MAX],
            created_at_utc=now,
        )
        try:
            notice_created, receipts_inserted = await asyncio.to_thread(
                self._access.record_dlq_notice_report,
                self._team_id,
                notice,
                receipt_keys,
                original_keys=original_keys,
                alias_receipts=alias_receipts,
                reported_at_utc=now,
            )
            return True, bool(notice_created or receipts_inserted > 0)
        except Exception:
            self._logger.exception(
                "Could not store dead-letter Inbox notice and receipts. "
                "event=protocol1_dlq_inbox_store_failed team=%s notice_id=%s",
                self._team_id,
                notice_id,
            )
            return False, False

    # -- recovery scan over UA1_DLQ_<team> (C03, C10, C20) -------------------------------------

    async def _fetch_stored_notice_batch(
        self,
        nc: Any,
        *,
        start_seq: int,
        cutoff: int,
        wildcard: str,
        deadline: float,
        stop: Optional[asyncio.Event],
    ) -> tuple[list[StoredStreamMessage], int, bool]:
        """Read up to ``_RECOVERY_LOOKUP_BATCH`` notices in ``[start_seq, cutoff]`` within ``deadline``."""

        batch: list[StoredStreamMessage] = []
        next_seq = start_seq
        reached_end = False
        while next_seq <= cutoff and len(batch) < _RECOVERY_LOOKUP_BATCH:
            if stop is not None and stop.is_set():
                return batch, next_seq, False
            stored = await get_stream_message(
                nc, self._dlq_stream, seq=next_seq, next_by_subj=wildcard, timeout=self._api_timeout_seconds
            )
            if stored is None or stored.seq > cutoff:
                reached_end = True
                break
            batch.append(stored)
            next_seq = stored.seq + 1
            if time.monotonic() >= deadline and next_seq <= cutoff:
                return batch, next_seq, False
        if next_seq > cutoff:
            reached_end = True
        return batch, next_seq, reached_end

    async def _filter_unreported_stored_notices(
        self, batch: Sequence[StoredStreamMessage]
    ) -> list[StoredStreamMessage]:
        """Filter out notices already recorded in ``protocol1_dlq_reported_notices`` in one batched DB call (C20)."""

        parsed_keys = [
            key
            for stored in batch
            if (key := parse_dlq_notice_subject(stored.subject, self._team_id)) is not None
        ]
        already = (
            await asyncio.to_thread(self._access.dlq_reported_copy_keys, self._team_id, parsed_keys)
            if parsed_keys
            else set()
        )
        return [
            stored
            for stored in batch
            if parse_dlq_notice_subject(stored.subject, self._team_id) not in already
        ]

    async def _inspect_unreported_batch(
        self,
        live: LiveHost,
        batch: Sequence[StoredStreamMessage],
        *,
        receiver: Receiver,
        now: datetime,
        departed_refs: frozenset[str],
        departed_ids: frozenset[str],
        departed_delivery_refs: frozenset[str],
        people_by_id: Mapping[str, PersonNow],
        verified_items: list[_VerifiedNoticeItem],
        invalid_items: list[_InvalidNoticeItem],
    ) -> bool:
        """Inspect all unreported notices in ``batch``; returns False if temporarily stalled."""

        unreported = await self._filter_unreported_stored_notices(batch)
        for stored in unreported:
            outcome = await self._inspect_stored_notice(
                live,
                stored,
                receiver=receiver,
                now=now,
                departed_refs=departed_refs,
                departed_ids=departed_ids,
                departed_delivery_refs=departed_delivery_refs,
                people_by_id=people_by_id,
            )
            if outcome == "temporary":
                return False
            self._append_notice_outcome(outcome, verified_items, invalid_items)
        return True

    async def _collect_unreported_notices_in_range(
        self,
        live: LiveHost,
        *,
        start_seq: int,
        cutoff: int,
        stop: Optional[asyncio.Event],
        deadline: float,
    ) -> Optional[tuple[list[_VerifiedNoticeItem], list[_InvalidNoticeItem], int, int]]:
        """Scan ``[start_seq, cutoff]`` in batched lookups within ``deadline``.

        Returns ``(verified, invalid, scanned_up_to_seq, messages_scanned)`` or ``None`` if interrupted/stalled.
        """

        now = _utc(self._clock())
        receiver = self._dlq_receiver(live)
        departed_refs, departed_ids, departed_delivery_refs, people_by_id = await asyncio.to_thread(
            self._people_directory_snapshot
        )
        verified_items: list[_VerifiedNoticeItem] = []
        invalid_items: list[_InvalidNoticeItem] = []
        next_seq = start_seq
        scanned_up_to = start_seq - 1
        messages_scanned = 0
        wildcard = dlq_notice_wildcard_subject(self._team_id)

        while next_seq <= cutoff:
            if stop is not None and stop.is_set():
                return None
            batch, next_seq, reached_end = await self._fetch_stored_notice_batch(
                live.nc, start_seq=next_seq, cutoff=cutoff, wildcard=wildcard, deadline=deadline, stop=stop
            )
            messages_scanned += len(batch)
            if batch:
                ok = await self._inspect_unreported_batch(
                    live,
                    batch,
                    receiver=receiver,
                    now=now,
                    departed_refs=departed_refs,
                    departed_ids=departed_ids,
                    departed_delivery_refs=departed_delivery_refs,
                    people_by_id=people_by_id,
                    verified_items=verified_items,
                    invalid_items=invalid_items,
                )
                if not ok:
                    return None
                scanned_up_to = batch[-1].seq
            if reached_end:
                scanned_up_to = cutoff
                break
            if time.monotonic() >= deadline:
                break
        return verified_items, invalid_items, scanned_up_to, messages_scanned

    async def _recovery_scan_bounds(
        self, live: LiveHost
    ) -> Optional[tuple[int, int, int, str]]:
        """Return ``(start_seq, cutoff, last_scanned, stream_created)`` or ``None`` if nothing to scan."""

        info = await stream_info(live.nc, self._dlq_stream, timeout=self._api_timeout_seconds)
        if info is None or info.messages == 0:
            return None
        consumer = await consumer_info(
            live.nc, self._dlq_stream, self._consumer_name, timeout=self._api_timeout_seconds
        )
        if consumer is None:
            return None
        cutoff = consumer_cutoff_seq(consumer)
        if cutoff <= 0 or cutoff < info.first_seq:
            return None

        last_scanned, saved_created = await asyncio.to_thread(
            self._access.get_dlq_scan_cursor, self._team_id, self._dlq_stream
        )
        # C10: Reset persisted cursor if UA1_DLQ_<team> was recreated with a fresh sequence range.
        if (saved_created and info.created and saved_created != info.created) or info.last_seq < last_scanned:
            last_scanned = 0
        if cutoff <= last_scanned:
            return None
        return max(info.first_seq, last_scanned + 1), cutoff, last_scanned, info.created

    async def recover_exhausted_notices(self, *, stop: Optional[asyncio.Event] = None) -> int:
        """Scan ``(last_scanned_seq, cutoff_seq]`` on ``UA1_DLQ_<team>`` in bounded passes to recover stranded notices."""

        started = time.monotonic()
        live = self._require_live()
        bounds = await self._recovery_scan_bounds(live)
        if bounds is None:
            return 0
        start_seq, cutoff, last_scanned, stream_created = bounds

        deadline = started + self._scan_budget_seconds
        collected = await self._collect_unreported_notices_in_range(
            live, start_seq=start_seq, cutoff=cutoff, stop=stop, deadline=deadline
        )
        if collected is None:
            return 0
        verified_items, invalid_items, scanned_up_to, messages_scanned = collected

        reported = 0
        if verified_items or invalid_items:
            recovered_count = await self._report_recovered_batch(verified_items, invalid_items, stop=stop)
            if recovered_count is None:
                return 0
            reported = recovered_count

        if scanned_up_to > last_scanned:
            await asyncio.to_thread(
                self._access.set_dlq_scan_cursor,
                self._team_id,
                self._dlq_stream,
                scanned_up_to,
                stream_created=stream_created,
                updated_at_utc=_utc(self._clock()),
            )
        duration_ms = (time.monotonic() - started) * 1000.0
        log_fn = self._logger.info if (reported > 0 or scanned_up_to < cutoff) else self._logger.debug
        log_fn(
            "Completed dead-letter notice recovery scan pass. event=protocol1_dlq_recovery_scan_pass "
            "team=%s scanned=%s recovered=%s cursor=%s cutoff=%s duration_ms=%.1f",
            self._team_id,
            messages_scanned,
            reported,
            scanned_up_to,
            cutoff,
            duration_ms,
        )
        return reported

    async def _inspect_stored_notice(
        self,
        live: LiveHost,
        stored: StoredStreamMessage,
        *,
        receiver: Receiver,
        now: datetime,
        departed_refs: frozenset[str],
        departed_ids: frozenset[str],
        departed_delivery_refs: frozenset[str] = frozenset(),
        people_by_id: Mapping[str, PersonNow],
    ) -> _VerifiedNoticeItem | _InvalidNoticeItem | str:
        try:
            verified = await live.verify(
                stored.data,
                receiver=receiver,
                arrived_on=stored.subject,
                now=now,
                replay=lambda _key: None,
                headers=dict(stored.headers),
                stored_at=_ns_to_datetime(stored.stored_at_ns),
            )
        except FrameRefused as refused:
            action = classify_durable_refusal(
                refused, own_installation=live.identity.installation, raw_bytes=stored.data
            )
            if action is not DurableRefusalAction.SET_ASIDE:
                return "temporary"
            return self._invalid_item_from_refusal(stored.subject, stored.data, stored.seq, refused.code)

        if verified.frame.kind != "dlq.notice":
            return self._invalid_item_from_refusal(stored.subject, stored.data, stored.seq, "unknown_kind")

        return await self._inspect_verified_notice(
            live,
            verified,
            departed_refs=departed_refs,
            departed_ids=departed_ids,
            departed_delivery_refs=departed_delivery_refs,
            people_by_id=people_by_id,
        )

    async def _report_recovered_batch(
        self,
        verified_items: Sequence[_VerifiedNoticeItem],
        invalid_items: Sequence[_InvalidNoticeItem],
        *,
        stop: Optional[asyncio.Event],
    ) -> Optional[int]:
        (
            fresh_verified,
            fresh_invalid,
            original_keys_map,
            batch_aliases,
            db_duplicate_aliases,
        ) = await self._dedupe_and_filter_batch(verified_items, invalid_items)
        await self._record_db_duplicate_aliases(db_duplicate_aliases)
        if not fresh_verified and not fresh_invalid:
            return 0
        receipt_keys = [
            *((item.issuer_runtime, item.copy_id) for item in fresh_verified),
            *((item.subject_runtime, item.copy_id) for item in fresh_invalid),
        ]
        notice_id = _notice_id_for_receipts(self._team_id, receipt_keys)
        delivered = await self._deliver_holding_on_outage(
            ackable_messages=(),
            notice_id=notice_id,
            verified_items=fresh_verified,
            invalid_items=fresh_invalid,
            receipt_keys=receipt_keys,
            original_keys=original_keys_map,
            alias_receipts=batch_aliases,
            stop=stop,
        )
        if not delivered:
            return None
        self._logger.warning(
            "Recovered stranded dead-letter notices from %s. "
            "event=protocol1_dlq_notices_recovered team=%s notice_id=%s count=%s invalid=%s",
            self._dlq_stream,
            self._team_id,
            notice_id,
            len(fresh_verified) + len(fresh_invalid),
            len(fresh_invalid),
        )
        return len(fresh_verified) + len(fresh_invalid)

    # -- CRIT-1 sweep of team work streams (A4, C08, C15) --------------------------------------

    async def _record_near_expiry_notice(self, item: NearExpiryMessage, *, now: datetime) -> bool:
        """Store an idempotent administrator Inbox notice for a work stream nearing ``max_age`` (F1)."""

        notice_id, title, summary = format_near_expiry_notice(self._team_id, item)
        notice = AccessNoticeV1(
            notice_id=notice_id,
            team_id=self._team_id,
            kind=AccessNoticeKind.QUEUED_MESSAGE_EXPIRING,
            recipient_roles=(PERSON_ROLE_ADMIN,),
            title=title,
            summary=summary,
            created_at_utc=now,
        )
        try:
            created = await asyncio.to_thread(self._access.create_notice_if_absent, notice)
        except Exception:
            self._logger.exception(
                "Could not store near-expiry Inbox notice for work stream. "
                "event=protocol1_dlq_near_expiry_inbox_failed team=%s stream=%s first_seq=%s",
                self._team_id,
                item.stream,
                item.first_seq,
            )
            return False
        if created:
            self._logger.warning(
                "Told administrators about a queued message nearing expiry. "
                "event=protocol1_dlq_near_expiry_notice team=%s notice_id=%s stream=%s first_seq=%s",
                self._team_id,
                notice_id,
                item.stream,
                item.first_seq,
            )
        return created

    async def _check_team_work_near_expiry(self, nc: Any, *, now: datetime) -> Optional[NearExpiryMessage]:
        """Read-only ``STREAM.INFO`` near-expiry check on ``UA1_TEAM_WORK_<team>`` (never sweeps it, C26)."""

        team_work_stream = f"UA1_TEAM_WORK_{self._team_id}"
        try:
            info = await stream_info(nc, team_work_stream, timeout=self._api_timeout_seconds)
        except Exception as exc:
            self._logger.warning(
                "Could not inspect UA1_TEAM_WORK stream info for near-expiry check. "
                "event=protocol1_dlq_team_work_near_expiry_check_failed team=%s stream=%s error_type=%s error=%s",
                self._team_id,
                team_work_stream,
                type(exc).__name__,
                exc,
            )
            return None
        if info is None:
            return None
        near = check_stream_near_expiry(info, now=now, margin_seconds=self._near_expiry_margin_seconds)
        if near is not None:
            self._logger.warning(
                "Oldest stored message in work stream is nearing max_age. "
                "event=protocol1_dlq_stream_near_expiry stream=%s first_seq=%s first_ts=%s "
                "remaining_seconds=%.1f max_age_seconds=%.1f messages=%s",
                near.stream,
                near.first_seq,
                near.first_ts,
                near.remaining_seconds,
                near.max_age_seconds,
                near.messages,
            )
        return near

    async def _check_orphaned_edge_messages(self, nc: Any, *, now: datetime) -> int:
        """Warn and notify administrators when ``UA1_EDGE_WORK_<team>`` holds messages for an edge with no consumer (C18)."""

        edge_stream = edge_stream_name(contract_transport(), self._team_id)
        try:
            result = await stream_subject_counts(
                nc,
                edge_stream,
                subjects_filter=edge_subjects_filter(self._team_id),
                timeout=self._api_timeout_seconds,
            )
            if result is None:
                return 0
            first_seq, subject_counts = result
            if not subject_counts:
                return 0
            consumers = await list_consumers(nc, edge_stream, timeout=self._api_timeout_seconds)
        except Exception as exc:
            self._logger.warning(
                "Could not inspect UA1_EDGE_WORK subjects for consumerless edge messages. "
                "event=protocol1_dlq_orphaned_edge_check_failed team=%s stream=%s error_type=%s error=%s",
                self._team_id,
                edge_stream,
                type(exc).__name__,
                exc,
            )
            return 0

        prefix = f"edge~{self._team_id}~"
        active_edges = {
            c.name[len(prefix):]
            for c in consumers
            if c.name.startswith(prefix) and len(c.name) > len(prefix)
        }
        by_edge: dict[str, int] = {}
        for subj, count in subject_counts.items():
            edge = edge_from_work_subject(self._team_id, subj)
            if edge is None or edge in active_edges:
                continue
            by_edge[edge] = by_edge.get(edge, 0) + count

        notified = 0
        for edge, total in sorted(by_edge.items()):
            self._logger.warning(
                "Messages are stored in %s for edge %s with no consumer; they will not be delivered. "
                "event=protocol1_dlq_orphaned_edge_messages team=%s stream=%s edge=%s messages=%d first_seq=%d",
                edge_stream,
                edge,
                self._team_id,
                edge_stream,
                edge,
                total,
                first_seq,
            )
            notice_id = f"orphaned_edge:{self._team_id}:{edge}:{first_seq}"
            notice = AccessNoticeV1(
                notice_id=notice_id,
                team_id=self._team_id,
                kind=AccessNoticeKind.QUEUED_MESSAGE_EXPIRING,
                recipient_roles=(PERSON_ROLE_ADMIN,),
                title=f"Unread messages are waiting for removed edge {edge}",
                summary=(
                    f"Stream {edge_stream} holds {total} message(s) addressed to edge '{edge}', "
                    f"which has no consumer. These messages will not be delivered until an edge "
                    f"with that id is declared or they expire from the stream."
                ),
                created_at_utc=now,
            )
            try:
                created = await asyncio.to_thread(self._access.create_notice_if_absent, notice)
            except Exception:
                self._logger.exception(
                    "Could not store orphaned-edge Inbox notice. "
                    "event=protocol1_dlq_orphaned_edge_inbox_failed team=%s stream=%s edge=%s",
                    self._team_id,
                    edge_stream,
                    edge,
                )
            else:
                if created:
                    notified += 1
        return notified

    async def sweep_work_streams(self, *, stop: Optional[asyncio.Event] = None) -> SweepSummary:
        """Sweep partition, pool, and edge streams of this team (idle backstop) and check near-expiry on all team work streams."""

        live = self._require_live()
        setter = DeadLetterSetter(live, logger=self._logger)
        streams = self.sweep_stream_names(live)
        now = _utc(self._clock())
        summary = await sweep_exhausted_streams(
            live.nc,
            streams,
            setter,
            team=self._team_id,
            stop=stop,
            logged_stranded=self._logged_stranded,
            now=now,
            near_expiry_margin_seconds=self._near_expiry_margin_seconds,
            timeout=self._api_timeout_seconds,
            logger=self._logger,
        )
        all_near_expiry = list(summary.near_expiry)
        if stop is None or not stop.is_set():
            team_work_near = await self._check_team_work_near_expiry(live.nc, now=now)
            if team_work_near is not None:
                all_near_expiry.append(team_work_near)
            await self._check_orphaned_edge_messages(live.nc, now=now)
        for item in all_near_expiry:
            if stop is not None and stop.is_set():
                break
            await self._record_near_expiry_notice(item, now=now)
        if len(all_near_expiry) != len(summary.near_expiry):
            summary = SweepSummary(
                streams_checked=summary.streams_checked,
                consumers_checked=summary.consumers_checked,
                messages_swept=summary.messages_swept,
                stopped_full=summary.stopped_full,
                duration_ms=summary.duration_ms,
                streams_failed=summary.streams_failed,
                near_expiry=tuple(all_near_expiry),
            )
        log_fn = (
            self._logger.warning
            if (summary.messages_swept > 0 or summary.stopped_full or summary.streams_failed > 0 or summary.near_expiry)
            else self._logger.debug
        )
        log_fn(
            "Completed team dead-letter sweep pass. event=protocol1_dlq_team_sweep_pass "
            "team=%s streams_checked=%s streams_failed=%s consumers_checked=%s "
            "messages_swept=%s near_expiry=%s stopped_full=%s duration_ms=%.1f",
            self._team_id,
            summary.streams_checked,
            summary.streams_failed,
            summary.consumers_checked,
            summary.messages_swept,
            len(summary.near_expiry),
            summary.stopped_full,
            summary.duration_ms,
        )
        return summary

    # -- shared raw-copy maintenance scan (C01 orphan cleanup + C04 departed safety net + C20) -

    def _reset_raw_scan_if_stream_changed(self, stream_created: str, last_seq: int) -> None:
        if (
            self._raw_scan_stream_created
            and stream_created
            and self._raw_scan_stream_created != stream_created
        ) or last_seq < self._orphan_confirmed_seq:
            self._orphan_confirmed_seq = 0
            self._raw_scan_resume_seq = None
            self._raw_scan_saw_young = False
            self._last_departed_targets = None
            self._departed_rewalk_targets = None
        if stream_created:
            self._raw_scan_stream_created = stream_created

    def _raw_scan_start_seq(
        self,
        *,
        first_seq: int,
        departed_targets: tuple[frozenset[str], frozenset[str], frozenset[str]],
    ) -> int:
        departed_refs, departed_ids, departed_delivery_refs = departed_targets
        has_departed = bool(departed_refs or departed_ids or departed_delivery_refs)
        if has_departed and self._last_departed_targets != departed_targets:
            if self._departed_rewalk_targets == departed_targets and self._raw_scan_resume_seq is not None:
                return max(first_seq, self._raw_scan_resume_seq)
            self._departed_rewalk_targets = departed_targets
            self._raw_scan_resume_seq = None
            self._raw_scan_saw_young = False
            return first_seq
        if self._departed_rewalk_targets is not None:
            self._departed_rewalk_targets = None
            self._raw_scan_resume_seq = None
            self._raw_scan_saw_young = False
        if self._raw_scan_resume_seq is not None:
            return max(first_seq, self._raw_scan_resume_seq)
        self._raw_scan_saw_young = False
        return max(first_seq, self._orphan_confirmed_seq + 1)

    def _advance_orphan_confirmed_seq(self, seq: int, *, saw_young_copy: bool) -> None:
        if not saw_young_copy and seq > self._orphan_confirmed_seq:
            self._orphan_confirmed_seq = seq

    def _pause_raw_copy_scan(self, next_seq: int, *, saw_young_copy: bool) -> None:
        self._raw_scan_resume_seq = next_seq
        self._raw_scan_saw_young = saw_young_copy

    async def _run_raw_copy_scan_loop(
        self,
        nc: Any,
        *,
        start_seq: int,
        last_seq: int,
        departed_refs: frozenset[str],
        departed_ids: frozenset[str],
        departed_delivery_refs: frozenset[str],
        orphan_cutoff_ns: int,
        deadline: float,
        stop: Optional[asyncio.Event],
    ) -> tuple[int, int, int, bool]:
        copies_scanned = 0
        departed_deleted = 0
        orphans_deleted = 0
        saw_young_copy = self._raw_scan_saw_young
        next_seq = start_seq
        wildcard = dlq_raw_wildcard_subject(self._team_id)

        while next_seq <= last_seq:
            if stop is not None and stop.is_set():
                self._pause_raw_copy_scan(next_seq, saw_young_copy=saw_young_copy)
                return copies_scanned, departed_deleted, orphans_deleted, True
            stored = await get_stream_message(
                nc, self._dlq_stream, seq=next_seq, next_by_subj=wildcard, timeout=self._api_timeout_seconds
            )
            if stored is None or stored.seq > last_seq:
                self._advance_orphan_confirmed_seq(last_seq, saw_young_copy=saw_young_copy)
                break
            copies_scanned += 1
            next_seq = stored.seq + 1
            outcome = await self._classify_and_clean_raw_copy(
                nc,
                stored,
                departed_refs=departed_refs,
                departed_ids=departed_ids,
                departed_delivery_refs=departed_delivery_refs,
                orphan_cutoff_ns=orphan_cutoff_ns,
                skip_orphan_check=stored.seq <= self._orphan_confirmed_seq,
            )
            departed_deleted += int(outcome == "departed")
            orphans_deleted += int(outcome == "orphan")
            if outcome == "young":
                saw_young_copy = True
            else:
                self._advance_orphan_confirmed_seq(stored.seq, saw_young_copy=saw_young_copy)
            if time.monotonic() >= deadline and next_seq <= last_seq:
                self._pause_raw_copy_scan(next_seq, saw_young_copy=saw_young_copy)
                return copies_scanned, departed_deleted, orphans_deleted, True
        return copies_scanned, departed_deleted, orphans_deleted, False

    async def scan_raw_copies(self, *, stop: Optional[asyncio.Event] = None) -> RawCopyScanReport:
        """Scan ``ua.v1.<team>.*.dlq.raw.*`` with a time budget, skipping already-confirmed paired copies (C20, C23)."""

        started = time.monotonic()
        live = self._require_live()
        info = await stream_info(live.nc, self._dlq_stream, timeout=self._api_timeout_seconds)
        if info is None or info.messages == 0:
            self._raw_scan_resume_seq = None
            self._raw_scan_saw_young = False
            self._departed_rewalk_targets = None
            return RawCopyScanReport(0, 0, 0, False, (time.monotonic() - started) * 1000.0)

        self._reset_raw_scan_if_stream_changed(info.created, info.last_seq)
        departed_targets = await asyncio.to_thread(self._departed_person_targets)
        departed_refs, departed_ids, departed_delivery_refs = departed_targets
        orphan_cutoff = _utc(self._clock()) - timedelta(seconds=self._orphan_grace_seconds)
        orphan_cutoff_ns = int(orphan_cutoff.timestamp() * 1_000_000_000)

        start_seq = self._raw_scan_start_seq(first_seq=info.first_seq, departed_targets=departed_targets)
        copies_scanned, departed_deleted, orphans_deleted, budget_reached = await self._run_raw_copy_scan_loop(
            live.nc,
            start_seq=start_seq,
            last_seq=info.last_seq,
            departed_refs=departed_refs,
            departed_ids=departed_ids,
            departed_delivery_refs=departed_delivery_refs,
            orphan_cutoff_ns=orphan_cutoff_ns,
            deadline=started + self._scan_budget_seconds,
            stop=stop,
        )
        if not budget_reached:
            self._raw_scan_resume_seq = None
            self._raw_scan_saw_young = False
            self._departed_rewalk_targets = None
            self._last_departed_targets = departed_targets

        duration_ms = (time.monotonic() - started) * 1000.0
        log_fn = (
            self._logger.info
            if (departed_deleted > 0 or orphans_deleted > 0 or budget_reached)
            else self._logger.debug
        )
        log_fn(
            "Completed dead-letter raw-copy maintenance pass. event=protocol1_dlq_raw_scan_pass "
            "team=%s copies_scanned=%s departed_deleted=%s orphans_deleted=%s budget_reached=%s "
            "confirmed_seq=%s duration_ms=%.1f",
            self._team_id,
            copies_scanned,
            departed_deleted,
            orphans_deleted,
            budget_reached,
            self._orphan_confirmed_seq,
            duration_ms,
        )
        return RawCopyScanReport(copies_scanned, departed_deleted, orphans_deleted, budget_reached, duration_ms)

    async def _classify_and_clean_raw_copy(
        self,
        nc: Any,
        stored: StoredStreamMessage,
        *,
        departed_refs: frozenset[str],
        departed_ids: frozenset[str],
        departed_delivery_refs: frozenset[str] = frozenset(),
        orphan_cutoff_ns: int,
        skip_orphan_check: bool = False,
    ) -> str:
        if (departed_refs or departed_ids or departed_delivery_refs) and raw_copy_names_person(
            stored.data,
            person_refs=departed_refs,
            person_ids=departed_ids,
            delivery_refs=departed_delivery_refs,
        ):
            if await delete_stream_message(nc, self._dlq_stream, stored.seq, timeout=self._api_timeout_seconds):
                self._logger.info(
                    "Deleted raw dead-letter copy naming a departed person during upkeep scan. "
                    "event=protocol1_dlq_departed_copy_deleted stream=%s seq=%s",
                    self._dlq_stream,
                    stored.seq,
                )
                return "departed"
            return "kept"
        if skip_orphan_check:
            return "confirmed"
        if stored.stored_at_ns > orphan_cutoff_ns:
            return "young"
        if await self._delete_if_orphan(nc, stored):
            return "orphan"
        return "confirmed"

    async def _delete_if_orphan(self, nc: Any, stored: StoredStreamMessage) -> bool:
        parsed = parse_dlq_raw_subject(stored.subject, self._team_id)
        if parsed is None:
            return False
        runtime, copy_id = parsed
        notice = await get_stream_message(
            nc,
            self._dlq_stream,
            last_by_subj=dlq_notice_subject(self._team_id, runtime, copy_id),
            timeout=self._api_timeout_seconds,
        )
        if notice is not None:
            return False
        deleted = await delete_stream_message(
            nc, self._dlq_stream, stored.seq, timeout=self._api_timeout_seconds
        )
        if deleted:
            self._logger.warning(
                "Deleted orphaned raw dead-letter copy with no matching notice after grace period. "
                "event=protocol1_dlq_orphan_raw_deleted stream=%s seq=%s runtime=%s copy_id=%s",
                self._dlq_stream,
                stored.seq,
                runtime,
                copy_id,
            )
        return deleted


class TeamPersonDepartureService:
    """Unified departed-person deletion for blobs and ``UA1_DLQ_<team>`` raw copies (A6, C04, C06, C11, C19)."""

    def __init__(
        self,
        *,
        team_id: str,
        live_fn: Callable[[], Optional[LiveHost]],
        people: PeopleDirectory,
        blobs: Optional[BlobService] = None,
        custody: Optional[Any] = None,
        access_repository: Optional[AccessRepository] = None,
        clock: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
        delete_budget_seconds: float = DEFAULT_DELETE_BUDGET_SECONDS,
        api_timeout_seconds: float = 5.0,
        logger: logging.Logger = _LOGGER,
    ) -> None:
        self._team_id = team_id
        self._dlq_stream = dlq_stream_name(team_id)
        self._live_fn = live_fn
        self._people = people
        self._blobs = blobs
        self._custody = custody
        self._access = access_repository
        self._clock = clock
        self._delete_budget_seconds = max(0.0, float(delete_budget_seconds))
        self._api_timeout_seconds = max(0.2, float(api_timeout_seconds))
        self._logger = logger
        self._active_runs: dict[str, _DepartureRun] = {}
        self._stopping = False

    @property
    def team_id(self) -> str:
        return self._team_id

    def active_continuation_count(self) -> int:
        return sum(
            1
            for run in self._active_runs.values()
            if run.continuation_task is not None and not run.continuation_task.done()
        )

    def cancel_continuations(self) -> None:
        """Cancel all active background departure scan continuations (on ``LockLost`` or shutdown)."""

        self._stopping = True
        for run in list(self._active_runs.values()):
            if run.continuation_task is not None and not run.continuation_task.done():
                run.continuation_task.cancel()
            if not run.initial_done.is_set():
                run.initial_reply = PersonDataDeleteReply(
                    outcome="runtime_error",
                    message="Team services stopped before departed-person deletion completed.",
                )
                run.initial_done.set()
        self._active_runs.clear()

    async def delete_person_data(
        self, person_ref: str, *, delivery_refs: Collection[str] = ()
    ) -> PersonDataDeleteReply:
        """Delete a departed person's blobs and ``UA1_DLQ_<team>`` raw copies (coalesced per person, C19, F9)."""

        person = await asyncio.to_thread(self._people.person_by_ref, person_ref)
        if person is None:
            return PersonDataDeleteReply(
                outcome="not_allowed",
                message="The person reference is not known in this team.",
            )
        if person.standing not in _DEPARTED_STANDINGS:
            self._logger.warning(
                "Refused team.delete_person_data for a person who has not departed. "
                "event=team_delete_person_data_active_refused team=%s person_id=%s standing=%s",
                self._team_id,
                person.person_id,
                person.describe(),
            )
            return PersonDataDeleteReply(
                outcome="not_allowed",
                message=f"Cannot delete team data for a person whose standing is {person.describe()}.",
            )

        incoming_refs = frozenset(str(ref) for ref in delivery_refs if isinstance(ref, str) and ref)
        all_delivery_refs = incoming_refs
        if self._access is not None:
            if incoming_refs:
                await asyncio.to_thread(
                    self._access.record_departed_delivery_refs,
                    self._team_id,
                    person.person_id,
                    sorted(incoming_refs),
                    recorded_at_utc=_utc(self._clock()),
                )
            persisted_refs = await asyncio.to_thread(
                self._access.list_departed_delivery_refs,
                self._team_id,
                person_id=person.person_id,
            )
            all_delivery_refs = incoming_refs | persisted_refs

        # C11 & C19: Check and register before any await so concurrent gateway + manager calls
        # coalesce onto one blob deletion and one DLQ scan with identical cumulative counts.
        existing = self._active_runs.get(person_ref)
        if existing is not None:
            if all_delivery_refs - existing.delivery_refs:
                existing.delivery_refs = existing.delivery_refs | all_delivery_refs
                existing.needs_rescan = True
            return await self._join_active_run(existing)

        run = _DepartureRun(
            person_ref=person_ref,
            person_id=person.person_id,
            delivery_refs=all_delivery_refs,
        )
        self._active_runs[person_ref] = run
        return await self._execute_initial_run(run)

    async def _join_active_run(self, run: _DepartureRun) -> PersonDataDeleteReply:
        if not run.initial_done.is_set():
            await run.initial_done.wait()
            if run.initial_error is not None:
                raise run.initial_error
            if run.initial_reply is not None:
                return run.initial_reply
        if run.blob_failed and self._blobs is not None and not self._stopping:
            await self._run_blob_deletion(run)
        if run.custody_failed and self._custody is not None and not self._stopping:
            await self._run_custody_departure(run)
        if run.blob_failed or run.custody_failed:
            error_parts = [
                part
                for part in (
                    run.blob_error if run.blob_failed else None,
                    run.custody_error if run.custody_failed else None,
                )
                if part
            ]
            return PersonDataDeleteReply(
                outcome="runtime_error",
                owners_removed=run.owners_removed,
                blobs_deleted=run.blobs_deleted,
                blobs_kept=run.blobs_kept,
                dlq_copies_deleted=run.dlq_copies_deleted,
                dlq_copies_kept=run.dlq_copies_kept,
                message=_short_message("; ".join(error_parts))
                if error_parts
                else "Departed-person cleanup failed and remains queued for retry.",
            )
        return PersonDataDeleteReply(
            outcome="retry_later",
            owners_removed=run.owners_removed,
            blobs_deleted=run.blobs_deleted,
            blobs_kept=run.blobs_kept,
            dlq_copies_deleted=run.dlq_copies_deleted,
            dlq_copies_kept=run.dlq_copies_kept,
            message="Dead-letter raw-copy scan is still continuing in the background.",
        )

    async def _run_blob_deletion(self, run: _DepartureRun) -> Optional[PersonDataDeleteReply]:
        """Run blob deletion into ``run``; returns a ``not_allowed`` reply only if standing flipped back to active."""

        if self._blobs is None:
            return None
        try:
            blob_res = await self._blobs.delete_person(run.person_ref)
        except Exception as exc:
            run.blob_failed = True
            run.blob_error = _short_message(f"Blob deletion failed: {exc}")
            self._logger.exception(
                "Departed-person blob deletion raised unexpectedly; continuing dead-letter raw-copy scan. "
                "event=team_delete_person_data_blobs_failed team=%s person_id=%s",
                self._team_id,
                run.person_id,
            )
            return None
        if blob_res.outcome == "not_allowed":
            return PersonDataDeleteReply(outcome="not_allowed", message=blob_res.message)
        run.owners_removed += blob_res.owners_removed
        run.blobs_deleted += blob_res.blobs_deleted
        run.blobs_kept = blob_res.blobs_kept
        if blob_res.outcome != "ok":
            run.blob_failed = True
            run.blob_error = blob_res.message or "One or more blobs could not be deleted and remain queued for retry."
        else:
            run.blob_failed = False
            run.blob_error = None
        return None

    async def _run_custody_departure(self, run: _DepartureRun) -> None:
        """Run task custody departure into ``run``; record failure for caller retry instead of swallowing (F27)."""

        if self._custody is None:
            return
        try:
            await self._custody.depart_person(run.person_ref)
        except Exception as exc:
            run.custody_failed = True
            run.custody_error = _short_message(f"Task custody cleanup failed: {exc}")
            self._logger.exception(
                "Departed-person task custody cleanup raised unexpectedly; continuing dead-letter scan. "
                "event=team_delete_person_data_custody_failed team=%s person_id=%s",
                self._team_id,
                run.person_id,
            )
        else:
            run.custody_failed = False
            run.custody_error = None

    async def _execute_initial_run(self, run: _DepartureRun) -> PersonDataDeleteReply:
        keep_registered = False
        try:
            refused = await self._run_blob_deletion(run)
            if refused is not None:
                run.initial_reply = refused
                return refused

            await self._run_custody_departure(run)

            # F4/FA-2: Always run the dead-letter raw-copy scan even when blob/custody cleanup reported an error,
            # preserving pending retries and returning combined counts.
            started = time.monotonic()
            finished = await self._scan_dlq_segment(run, budget_seconds=self._delete_budget_seconds)
            while finished and run.needs_rescan and not self._stopping:
                run.needs_rescan = False
                run.next_seq = 1
                remaining = max(0.0, self._delete_budget_seconds - (time.monotonic() - started))
                finished = await self._scan_dlq_segment(run, budget_seconds=remaining)
            if finished:
                if run.blob_failed or run.custody_failed:
                    error_parts = [
                        part
                        for part in (
                            run.blob_error if run.blob_failed else None,
                            run.custody_error if run.custody_failed else None,
                        )
                        if part
                    ]
                    reply = PersonDataDeleteReply(
                        outcome="runtime_error",
                        owners_removed=run.owners_removed,
                        blobs_deleted=run.blobs_deleted,
                        blobs_kept=run.blobs_kept,
                        dlq_copies_deleted=run.dlq_copies_deleted,
                        dlq_copies_kept=run.dlq_copies_kept,
                        message=_short_message("; ".join(error_parts))
                        if error_parts
                        else "Departed-person cleanup failed and remains queued for retry.",
                    )
                    run.initial_reply = reply
                    self._logger.warning(
                        "Departed-person dead-letter scan finished, but blob or custody cleanup had errors queued for retry. "
                        "event=team_delete_person_data_partial_error team=%s person_id=%s "
                        "blob_failed=%s custody_failed=%s owners_removed=%s blobs_deleted=%s "
                        "blobs_kept=%s dlq_copies_deleted=%s dlq_copies_kept=%s",
                        self._team_id,
                        run.person_id,
                        run.blob_failed,
                        run.custody_failed,
                        run.owners_removed,
                        run.blobs_deleted,
                        run.blobs_kept,
                        run.dlq_copies_deleted,
                        run.dlq_copies_kept,
                    )
                    return reply
                reply = PersonDataDeleteReply(
                    outcome="ok",
                    owners_removed=run.owners_removed,
                    blobs_deleted=run.blobs_deleted,
                    blobs_kept=run.blobs_kept,
                    dlq_copies_deleted=run.dlq_copies_deleted,
                    dlq_copies_kept=run.dlq_copies_kept,
                )
                run.initial_reply = reply
                self._logger.info(
                    "Deleted departed person's team data. event=team_delete_person_data_ok "
                    "team=%s person_id=%s owners_removed=%s blobs_deleted=%s blobs_kept=%s "
                    "dlq_copies_deleted=%s dlq_copies_kept=%s",
                    self._team_id,
                    run.person_id,
                    run.owners_removed,
                    run.blobs_deleted,
                    run.blobs_kept,
                    run.dlq_copies_deleted,
                    run.dlq_copies_kept,
                )
                return reply

            # F6: Never start a background continuation once team services is stopping.
            if self._stopping:
                reply = PersonDataDeleteReply(
                    outcome="runtime_error",
                    owners_removed=run.owners_removed,
                    blobs_deleted=run.blobs_deleted,
                    blobs_kept=run.blobs_kept,
                    dlq_copies_deleted=run.dlq_copies_deleted,
                    dlq_copies_kept=run.dlq_copies_kept,
                    message="Team services stopped before departed-person deletion completed.",
                )
                run.initial_reply = reply
                self._logger.warning(
                    "Departed-person dead-letter scan stopped before finishing because team services is shutting down. "
                    "event=team_delete_person_data_stopped team=%s person_id=%s next_seq=%s "
                    "dlq_copies_deleted=%s dlq_copies_kept=%s",
                    self._team_id,
                    run.person_id,
                    run.next_seq,
                    run.dlq_copies_deleted,
                    run.dlq_copies_kept,
                )
                return reply

            keep_registered = True
            run.continuation_task = asyncio.create_task(self._run_continuation(run))
            error_parts = [
                part
                for part in (
                    run.blob_error if run.blob_failed else None,
                    run.custody_error if run.custody_failed else None,
                )
                if part
            ]
            has_failure = run.blob_failed or run.custody_failed
            outcome = "runtime_error" if has_failure else "retry_later"
            budget_suffix = "Dead-letter raw-copy scan reached its time budget and continues in the background."
            if has_failure and error_parts:
                msg = _short_message(f"{'; '.join(error_parts)} {budget_suffix}")
            elif has_failure:
                msg = f"Departed-person cleanup failed and remains queued for retry. {budget_suffix}"
            else:
                msg = budget_suffix
            reply = PersonDataDeleteReply(
                outcome=outcome,
                owners_removed=run.owners_removed,
                blobs_deleted=run.blobs_deleted,
                blobs_kept=run.blobs_kept,
                dlq_copies_deleted=run.dlq_copies_deleted,
                dlq_copies_kept=run.dlq_copies_kept,
                message=msg,
            )
            run.initial_reply = reply
            self._logger.warning(
                "Departed-person dead-letter scan reached its time budget; continuing in background. "
                "event=team_delete_person_data_retry_later team=%s person_id=%s outcome=%s "
                "owners_removed=%s blobs_deleted=%s blobs_kept=%s dlq_copies_deleted=%s dlq_copies_kept=%s next_seq=%s",
                self._team_id,
                run.person_id,
                outcome,
                run.owners_removed,
                run.blobs_deleted,
                run.blobs_kept,
                run.dlq_copies_deleted,
                run.dlq_copies_kept,
                run.next_seq,
            )
            return reply
        except Exception as exc:
            run.initial_error = exc
            raise
        finally:
            if not keep_registered and self._active_runs.get(run.person_ref) is run:
                self._active_runs.pop(run.person_ref, None)
            run.initial_done.set()

    async def _handle_dlq_copy_for_departure(
        self, nc: Any, stored: StoredStreamMessage, run: _DepartureRun
    ) -> None:
        if raw_copy_names_person(
            stored.data,
            person_ref=run.person_ref,
            person_id=run.person_id,
            delivery_refs=run.delivery_refs,
        ):
            if await delete_stream_message(nc, self._dlq_stream, stored.seq, timeout=self._api_timeout_seconds):
                run.dlq_copies_deleted += 1
        else:
            run.dlq_copies_kept += 1

    async def _scan_dlq_segment(
        self,
        run: _DepartureRun,
        *,
        budget_seconds: Optional[float],
    ) -> bool:
        """Scan raw copies from ``run.next_seq``; returns True when the stream end is reached."""

        live = self._live_fn()
        if live is None:
            raise RuntimeError("Team services LiveHost is not started yet.")
        info = await stream_info(live.nc, self._dlq_stream, timeout=self._api_timeout_seconds)
        if info is None or info.messages == 0:
            return True

        deadline = None if budget_seconds is None else time.monotonic() + budget_seconds
        wildcard = dlq_raw_wildcard_subject(self._team_id)
        run.next_seq = max(run.next_seq, info.first_seq)

        while run.next_seq <= info.last_seq:
            if self._stopping:
                return False
            stored = await get_stream_message(
                live.nc, self._dlq_stream, seq=run.next_seq, next_by_subj=wildcard, timeout=self._api_timeout_seconds
            )
            if stored is None or stored.seq > info.last_seq:
                break
            run.next_seq = stored.seq + 1
            await self._handle_dlq_copy_for_departure(live.nc, stored, run)
            if deadline is not None and time.monotonic() >= deadline and run.next_seq <= info.last_seq:
                return False

        return True

    async def _run_continuation(self, run: _DepartureRun) -> None:
        try:
            completed = await self._scan_dlq_segment(run, budget_seconds=None)
            while completed and run.needs_rescan and not self._stopping:
                run.needs_rescan = False
                run.next_seq = 1
                completed = await self._scan_dlq_segment(run, budget_seconds=None)
            if completed:
                self._logger.info(
                    "Finished background departed-person dead-letter scan. "
                    "event=team_delete_person_data_continuation_ok team=%s person_id=%s "
                    "dlq_copies_deleted=%s dlq_copies_kept=%s",
                    self._team_id,
                    run.person_id,
                    run.dlq_copies_deleted,
                    run.dlq_copies_kept,
                )
            else:
                self._logger.warning(
                    "Background departed-person dead-letter scan stopped before reaching stream end. "
                    "event=team_delete_person_data_continuation_stopped team=%s person_id=%s next_seq=%s "
                    "dlq_copies_deleted=%s dlq_copies_kept=%s",
                    self._team_id,
                    run.person_id,
                    run.next_seq,
                    run.dlq_copies_deleted,
                    run.dlq_copies_kept,
                )
        except asyncio.CancelledError:
            raise
        except Exception:
            self._logger.exception(
                "Background departed-person dead-letter scan failed; upkeep will finish cleanup. "
                "event=team_delete_person_data_continuation_failed team=%s person_id=%s",
                self._team_id,
                run.person_id,
            )
        finally:
            # C19: Remove on completion or failure so any later departure starts fresh.
            if self._active_runs.get(run.person_ref) is run:
                self._active_runs.pop(run.person_ref, None)


class TeamPersonDataOperations:
    """Protocol 1 ``svc.team`` operation family for ``team.delete_person_data`` plus DLQ watch/upkeep."""

    def __init__(
        self,
        *,
        dead_letters: DeadLetterService,
        departure: TeamPersonDepartureService,
        people: PeopleDirectory,
        logger: logging.Logger = _LOGGER,
    ) -> None:
        self._dead_letters = dead_letters
        self._departure = departure
        self._people = people
        self._logger = logger

    @property
    def dead_letters(self) -> DeadLetterService:
        return self._dead_letters

    @property
    def departure(self) -> TeamPersonDepartureService:
        return self._departure

    def handlers(self) -> dict[str, Callable[[VerifiedFrame], Any]]:
        return {"team.delete_person_data": self.handle_delete_person_data}

    async def _run(self, stop: asyncio.Event) -> None:
        try:
            await self._dead_letters.run(stop)
        finally:
            self._departure.cancel_continuations()

    async def _maintain(self) -> None:
        await self._dead_letters.maintain()

    def _close(self) -> None:
        self._departure.cancel_continuations()

    def family(self) -> OperationFamily:
        # C20: Do not block svc.team startup on dead-letter stream scans (prepare=None);
        # maintain() and run() handle bounded recovery and upkeep once serving starts.
        return OperationFamily(
            self.handlers(),
            side_by_side=TEAM_PERSON_DATA_SIDE_BY_SIDE_KINDS,
            upkeep=self._maintain,
            close=self._close,
            run=self._run,
        )

    async def handle_delete_person_data(self, verified: VerifiedFrame) -> dict[str, Any]:
        certificate = verified.certificate
        if certificate is None:
            return {"outcome": "not_allowed", "message": "Sender certificate is missing."}

        if GATEWAY_ROLE not in set(certificate.roles):
            return {
                "outcome": "not_allowed",
                "message": "Only the gateway may delete a departed person's team data.",
            }
        check = await asyncio.to_thread(command_person, verified, self._people, self._logger)
        if check.person is None:
            return {"outcome": "not_allowed", "message": _short_message(check.reason)}
        if not is_administrator(check.person.roles):
            self._logger.warning(
                "Refused team.delete_person_data from a non-administrator. "
                "event=team_delete_person_data_admin_required team=%s person_id=%s",
                self._departure.team_id,
                check.person.person_id,
            )
            return {
                "outcome": "not_allowed",
                "message": "Only an administrator may delete a departed person's team data.",
            }

        body = verified.require_body(TeamDeletePersonDataBody)
        raw_delivery_refs = wire_optional(body.delivery_refs)
        delivery_refs = (
            tuple(str(ref) for ref in raw_delivery_refs if isinstance(ref, str) and ref)
            if raw_delivery_refs
            else ()
        )
        try:
            result = await self._departure.delete_person_data(str(body.person), delivery_refs=delivery_refs)
        except Exception as exc:
            self._logger.exception(
                "Departed-person team data deletion failed unexpectedly. "
                "event=team_delete_person_data_failed team=%s",
                self._departure.team_id,
            )
            return {
                "outcome": "runtime_error",
                "message": _short_message(f"Departed person data deletion failed: {exc}"),
            }
        return result.to_wire_body()


__all__ = [
    "DEAD_LETTER_NOTICE_REASON",
    "DEFAULT_DELETE_BUDGET_SECONDS",
    "DEFAULT_NOTICE_ACK_WAIT_SECONDS",
    "DEFAULT_ORPHAN_GRACE_SECONDS",
    "DEFAULT_SCAN_BUDGET_SECONDS",
    "DLQ_MAX_AGE_SECONDS",
    "DLQ_RETENTION_DAYS",
    "LISTED_IN_NOTICE",
    "RECEIPT_RETENTION_SECONDS",
    "REPORT_QUIET_MINUTES",
    "TEAM_PERSON_DATA_KINDS",
    "TEAM_PERSON_DATA_SIDE_BY_SIDE_KINDS",
    "WATCH_BATCH",
    "ChatNoticeSender",
    "DeadLetterMaintenanceReport",
    "DeadLetterService",
    "FormattedAdminNotice",
    "PersonDataDeleteReply",
    "Protocol1AdminNoticeSender",
    "RawCopyScanReport",
    "TeamPersonDataOperations",
    "TeamPersonDepartureService",
    "format_dlq_admin_notice",
]
