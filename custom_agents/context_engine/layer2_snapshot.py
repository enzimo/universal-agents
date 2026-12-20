"""Canonical frozen Layer-2 epoch snapshots and bounded Last-Write-Wins context deltas.

Layer-2 context (SOUL.md / workspace scope, instance delivery setup, team routing,
person role, and domain-grouped coremem/usermem facts) freezes deterministically per
epoch so system-prompt prefixes stay byte-identical across routine turns.

Routine mid-epoch additions or edits append compact ``<context_delta rev="k">``
entries via compare-and-swap on ``(context_epoch_id, snapshot_revision, delta_rev)``
without modifying the frozen Layer-2 block. Explicit memory deletions or retractions,
person departures, delta-cap overflows, owner/agent mismatches, and batch compactions
immediately force a clean snapshot rebake so retracted rules physically disappear.

Persistence safety rules:
- Only top-level, unfocused, undegraded turns matching the conversation's bound agent
  type and verified person, whose memory bank reads succeeded, reconcile or write the
  stored epoch snapshot.
- Delegated workers, focused recovery/plan-step turns, overflow-degraded turns, and
  turns where memory hydration failed receive an ephemeral in-memory snapshot and
  never overwrite or rebake the conversation's stored epoch.
- Facts are compared by ``(fact_uuid, fact_sha256, summary_sha256)`` and dates are
  formatted using the snapshot's pinned ``display_timezone``, so cross-timezone
  requests never create spurious deltas.
"""

from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, Optional

from storage.conversation_repository import ContextEpochConflictError
from storage.pinned_memory_repository import COREMEM_BANK, USERMEM_BANK, fact_text_sha256
from time_presentation import format_user_date, resolve_user_timezone

logger = logging.getLogger(__name__)

LAYER2_SNAPSHOT_SCHEMA_VERSION = 1
DEFAULT_FRONTIER_MAX_DELTAS = 5
DEFAULT_SMALL_MODEL_MAX_DELTAS = 3
DEFAULT_SMALL_MODEL_WINDOW_THRESHOLD = 65_536
FACT_SUMMARY_MARKER = "[summary]"

ORDERED_LAYER2_SECTION_KEYS: tuple[str, ...] = (
    "workspace_user_context",
    "instance_delivery_context",
    "team_routing_context",
    "person_role_context",
)

BankReadStatus = Literal["loaded", "skipped", "error"]


@dataclass(frozen=True)
class Layer2SnapshotConfig:
    max_deltas_per_epoch: int = DEFAULT_FRONTIER_MAX_DELTAS
    small_model_max_deltas_per_epoch: int = DEFAULT_SMALL_MODEL_MAX_DELTAS
    small_model_window_threshold_tokens: int = DEFAULT_SMALL_MODEL_WINDOW_THRESHOLD

    def effective_delta_cap(self, context_window_tokens: Optional[int]) -> int:
        if (
            context_window_tokens is not None
            and int(context_window_tokens) > 0
            and int(context_window_tokens) <= self.small_model_window_threshold_tokens
        ):
            return max(1, int(self.small_model_max_deltas_per_epoch))
        return max(1, int(self.max_deltas_per_epoch))


@dataclass(frozen=True)
class Layer2FactEntry:
    bank: str
    memory_id: int
    fact_uuid: str
    domain: str
    fact_sha256: str
    summary_sha256: str
    valid_from_utc: str
    invalid_after_utc: Optional[str]
    rendered_text: str
    line: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "bank": self.bank,
            "memory_id": int(self.memory_id),
            "fact_uuid": self.fact_uuid,
            "domain": self.domain,
            "fact_sha256": self.fact_sha256,
            "summary_sha256": self.summary_sha256,
            "valid_from_utc": self.valid_from_utc,
            "invalid_after_utc": self.invalid_after_utc,
            "rendered_text": self.rendered_text,
            "line": self.line,
        }


@dataclass(frozen=True)
class Layer2ReconcileResult:
    snapshot_doc: dict[str, Any]
    snapshot_sha256: str
    snapshot_text: str
    deltas: list[dict[str, Any]] = field(default_factory=list)
    delta_rev: int = 0
    snapshot_revision: int = 0
    context_epoch_id: Optional[str] = None
    rebaked: bool = False
    rebake_reason: Optional[str] = None
    persisted: bool = False
    ephemeral_reason: Optional[str] = None


def _single_line_text(value: str) -> str:
    return " ".join(part.strip() for part in str(value or "").splitlines() if part.strip())


def _normalize_group_label(value: Any) -> str:
    if not isinstance(value, str):
        return ""
    return " ".join(value.strip().lower().split())


def _domain_group_key(row: Any) -> tuple[int, str]:
    metadata = getattr(row, "metadata", None)
    if isinstance(metadata, Mapping):
        for field_name in ("domain", "category"):
            label = _normalize_group_label(metadata.get(field_name))
            if label:
                return (0, label)
    raw_tags = getattr(row, "tags", None)
    if isinstance(raw_tags, (list, tuple, set, frozenset)):
        normalized_tags = sorted(label for tag in raw_tags if (label := _normalize_group_label(tag)))
        if normalized_tags:
            return (0, normalized_tags[0])
    return (1, "")


def _fact_sort_key(row: Any) -> tuple[tuple[int, str], int, str]:
    try:
        memory_id = int(getattr(row, "memory_id", 0))
    except (TypeError, ValueError):
        memory_id = 0
    return (_domain_group_key(row), memory_id, str(getattr(row, "fact_uuid", "") or ""))


def build_fact_entries(
    rows: Sequence[Any],
    *,
    bank: str,
    display_timezone_name: Optional[str],
    min_summary_chars: int = 240,
) -> list[dict[str, Any]]:
    """Build canonical, domain-sorted Layer-2 fact entries pinned to ``display_timezone_name``."""

    resolved_tz = resolve_user_timezone(display_timezone_name)
    entries: list[dict[str, Any]] = []
    for row in sorted(rows, key=_fact_sort_key):
        raw_fact = str(getattr(row, "fact_text", "") or "")
        single_line_fact = _single_line_text(raw_fact)
        current_summary = getattr(row, "current_summary_text", None)
        single_line_summary = _single_line_text(current_summary) if current_summary else ""
        summarized_text = f"{single_line_summary} {FACT_SUMMARY_MARKER}" if single_line_summary else ""
        use_summary = (
            len(raw_fact) > min_summary_chars
            and bool(single_line_summary)
            and len(summarized_text) < len(single_line_fact)
        )
        rendered_text = summarized_text if use_summary else single_line_fact
        valid_from = str(getattr(row, "valid_from_utc", "") or "")
        invalid_after = getattr(row, "invalid_after_utc", None)
        since_date = format_user_date(valid_from, display_timezone=resolved_tz)
        if invalid_after:
            until_date = format_user_date(str(invalid_after), display_timezone=resolved_tz)
            date_span = f"since {since_date}, until {until_date}"
        else:
            date_span = f"since {since_date}"
        memory_id = int(getattr(row, "memory_id", 0))
        fact_uuid = str(getattr(row, "fact_uuid", "") or "")
        domain = _domain_group_key(row)[1]
        summary_sha = (
            hashlib.sha256(single_line_summary.encode("utf-8")).hexdigest()
            if use_summary
            else ""
        )
        entry = Layer2FactEntry(
            bank=bank,
            memory_id=memory_id,
            fact_uuid=fact_uuid,
            domain=domain,
            fact_sha256=fact_text_sha256(raw_fact),
            summary_sha256=summary_sha,
            valid_from_utc=valid_from,
            invalid_after_utc=str(invalid_after) if invalid_after else None,
            rendered_text=rendered_text,
            line=f"[{memory_id}] {rendered_text} ({date_span})",
        )
        entries.append(entry.to_dict())
    return entries


def build_layer2_snapshot_document(
    *,
    agent_type: str,
    owner_canonical_user_id: Optional[str],
    display_timezone: Optional[str],
    sections: Mapping[str, str],
    coremem_facts: Sequence[Mapping[str, Any]] = (),
    usermem_facts: Sequence[Mapping[str, Any]] = (),
) -> dict[str, Any]:
    """Construct a deterministic, zero-non-determinism Layer-2 snapshot document."""

    ordered_sections = {
        key: str(sections.get(key) or "")
        for key in ORDERED_LAYER2_SECTION_KEYS
        if str(sections.get(key) or "").strip()
    }
    return {
        "schema_version": LAYER2_SNAPSHOT_SCHEMA_VERSION,
        "agent_type": str(agent_type or "").strip(),
        "owner_canonical_user_id": str(owner_canonical_user_id or "").strip() or None,
        "display_timezone": str(display_timezone or "UTC").strip() or "UTC",
        "sections": ordered_sections,
        "banks": {
            COREMEM_BANK: [dict(item) for item in coremem_facts],
            USERMEM_BANK: [dict(item) for item in usermem_facts],
        },
    }


def canonical_snapshot_sha256(snapshot_doc: Mapping[str, Any]) -> str:
    """Compute a deterministic SHA-256 hex digest of a Layer-2 snapshot document."""
    encoded = json.dumps(
        snapshot_doc,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        default=str,
    )
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def render_layer2_snapshot(
    snapshot_doc: Mapping[str, Any],
    *,
    exclude_sections: Sequence[str] = (),
) -> str:
    """Render a frozen Layer-2 snapshot document into deterministic prompt text."""

    excluded = set(exclude_sections or ())
    parts: list[str] = []
    sections = snapshot_doc.get("sections") if isinstance(snapshot_doc.get("sections"), Mapping) else {}
    for key in ORDERED_LAYER2_SECTION_KEYS:
        if key in excluded:
            continue
        text = str(sections.get(key) or "").strip()
        if text:
            parts.append(text)

    banks = snapshot_doc.get("banks") if isinstance(snapshot_doc.get("banks"), Mapping) else {}
    for bank, heading in ((COREMEM_BANK, "## Core Memory"), (USERMEM_BANK, "## User Memory")):
        if bank in excluded:
            continue
        facts = banks.get(bank) or []
        if not facts:
            continue
        lines = [
            heading,
            f'Use read_memory_facts(bank="{bank}", memory_ids=[...]) for full text of {FACT_SUMMARY_MARKER} facts, tags, or metadata.',
        ]
        for fact in facts:
            line = str(fact.get("line") or "").strip()
            if line:
                lines.append(line)
        parts.append("\n".join(lines))

    return "\n\n".join(parts)


def render_context_deltas(deltas: Sequence[Mapping[str, Any]]) -> str:
    """Render accumulated bounded Last-Write-Wins ``<context_delta rev="k">`` entries."""

    blocks: list[str] = []
    for delta in sorted(deltas, key=lambda item: int(item.get("rev") or 0)):
        rev = int(delta.get("rev") or 0)
        lines: list[str] = []
        for change in delta.get("changes") or ():
            if not isinstance(change, Mapping):
                continue
            kind = str(change.get("kind") or "")
            if kind == "fact":
                bank = str(change.get("bank") or "")
                memory_id = change.get("memory_id")
                line = str(change.get("line") or "").strip()
                if line:
                    lines.append(f"[{bank}:{memory_id}] {line}")
            elif kind == "section":
                sec_name = str(change.get("section") or "")
                text = str(change.get("text") or "").strip()
                if text:
                    lines.append(f"[section:{sec_name}]\n{text}")
        if lines:
            body = "\n".join(lines)
            blocks.append(f'<context_delta rev="{rev}">\n{body}\n</context_delta>')
    return "\n\n".join(blocks)


def consolidate_active_deltas(deltas: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Compute the Last-Write-Wins net active override list since rev=0 for Layer-4 brief consolidation."""

    by_key: dict[tuple[str, str], dict[str, Any]] = {}
    for delta in sorted(deltas, key=lambda item: int(item.get("rev") or 0)):
        rev = int(delta.get("rev") or 0)
        for change in delta.get("changes") or ():
            if not isinstance(change, Mapping):
                continue
            kind = str(change.get("kind") or "")
            if kind == "fact":
                bank = str(change.get("bank") or "")
                memory_id = str(change.get("memory_id") or "")
                key = ("fact", f"{bank}:{memory_id}")
                by_key[key] = {
                    "rev": rev,
                    "kind": "fact",
                    "key": f"{bank}:{memory_id}",
                    "bank": bank,
                    "memory_id": change.get("memory_id"),
                    "fact_uuid": change.get("fact_uuid"),
                    "line": str(change.get("line") or "").strip(),
                }
            elif kind == "section":
                sec_name = str(change.get("section") or "")
                key = ("section", sec_name)
                by_key[key] = {
                    "rev": rev,
                    "kind": "section",
                    "key": sec_name,
                    "section": sec_name,
                    "text": str(change.get("text") or "").strip(),
                }
    return sorted(by_key.values(), key=lambda item: (int(item.get("rev") or 0), str(item.get("key") or "")))


def _effective_state(
    base_snapshot: Mapping[str, Any],
    deltas: Sequence[Mapping[str, Any]],
) -> tuple[dict[str, str], dict[str, dict[int, dict[str, Any]]]]:
    """Apply active deltas in rev order on top of ``base_snapshot`` using Last-Write-Wins semantics."""

    sections = dict(base_snapshot.get("sections") or {})
    banks_raw = base_snapshot.get("banks") if isinstance(base_snapshot.get("banks"), Mapping) else {}
    banks: dict[str, dict[int, dict[str, Any]]] = {
        COREMEM_BANK: {},
        USERMEM_BANK: {},
    }
    for bank in (COREMEM_BANK, USERMEM_BANK):
        for entry in banks_raw.get(bank) or ():
            if isinstance(entry, Mapping):
                banks[bank][int(entry.get("memory_id") or 0)] = dict(entry)

    for delta in sorted(deltas, key=lambda item: int(item.get("rev") or 0)):
        for change in delta.get("changes") or ():
            if not isinstance(change, Mapping):
                continue
            kind = str(change.get("kind") or "")
            if kind == "fact":
                bank = str(change.get("bank") or "")
                if bank in banks:
                    banks[bank][int(change.get("memory_id") or 0)] = dict(change)
            elif kind == "section":
                sec_name = str(change.get("section") or "")
                if sec_name in ORDERED_LAYER2_SECTION_KEYS:
                    sections[sec_name] = str(change.get("text") or "")
    return sections, banks


def _fact_fingerprint(entry: Mapping[str, Any]) -> tuple[str, str, str, str, Optional[str]]:
    """Compare facts strictly by stable content hashes and validity bounds, ignoring timezone rendering."""
    return (
        str(entry.get("fact_uuid") or ""),
        str(entry.get("fact_sha256") or ""),
        str(entry.get("summary_sha256") or ""),
        str(entry.get("valid_from_utc") or ""),
        entry.get("invalid_after_utc"),
    )


def _diff_against_effective(
    *,
    base_snapshot: Mapping[str, Any],
    deltas: Sequence[Mapping[str, Any]],
    live_snapshot: Mapping[str, Any],
    bank_status: Mapping[str, BankReadStatus],
) -> tuple[Optional[str], list[dict[str, Any]]]:
    """Compare live Layer-2 state against effective epoch state.

    Returns ``(rebake_reason, delta_changes)``. A non-empty ``rebake_reason`` means
    an explicit deletion, retraction, or scope mismatch occurred and requires an
    immediate clean snapshot rebake.
    """

    if str(base_snapshot.get("owner_canonical_user_id") or "") != str(
        live_snapshot.get("owner_canonical_user_id") or ""
    ):
        return "owner_mismatch", []
    if str(base_snapshot.get("agent_type") or "") != str(live_snapshot.get("agent_type") or ""):
        return "agent_type_mismatch", []

    eff_sections, eff_banks = _effective_state(base_snapshot, deltas)
    live_sections = live_snapshot.get("sections") if isinstance(live_snapshot.get("sections"), Mapping) else {}
    live_banks_raw = live_snapshot.get("banks") if isinstance(live_snapshot.get("banks"), Mapping) else {}

    changes: list[dict[str, Any]] = []

    for sec_key in ORDERED_LAYER2_SECTION_KEYS:
        prev_text = str(eff_sections.get(sec_key) or "").strip()
        live_text = str(live_sections.get(sec_key) or "").strip()
        if prev_text == live_text:
            continue
        # Removing or shrinking a static section (e.g. removing a SOUL.md rule) forces a clean rebake.
        if prev_text and (not live_text or len(live_text) < len(prev_text)):
            return f"section_retracted:{sec_key}", []
        changes.append({"kind": "section", "section": sec_key, "text": live_text})

    for bank in (COREMEM_BANK, USERMEM_BANK):
        status = bank_status.get(bank, "skipped")
        if status != "loaded":
            # Only a verified successful read can prove a deletion or addition.
            continue
        prev_by_id = eff_banks.get(bank, {})
        live_list = [dict(item) for item in (live_banks_raw.get(bank) or ())]
        live_by_id = {int(item.get("memory_id") or 0): item for item in live_list}
        live_uuids = {str(item.get("fact_uuid") or "") for item in live_list if item.get("fact_uuid")}

        for prev_id, prev_entry in prev_by_id.items():
            prev_uuid = str(prev_entry.get("fact_uuid") or "")
            if prev_uuid and prev_uuid not in live_uuids:
                return f"memory_deleted:{bank}", []
            live_match = live_by_id.get(prev_id)
            if live_match is None:
                return f"memory_deleted:{bank}", []
            if prev_uuid and str(live_match.get("fact_uuid") or "") != prev_uuid:
                # Same display memory_id now belongs to a different fact_uuid -> old fact was deleted.
                return f"memory_deleted:{bank}", []

        for live_id, live_entry in sorted(live_by_id.items()):
            prev_entry = prev_by_id.get(live_id)
            if prev_entry is None or _fact_fingerprint(prev_entry) != _fact_fingerprint(live_entry):
                changes.append(
                    {
                        "kind": "fact",
                        "bank": bank,
                        "memory_id": live_id,
                        "fact_uuid": live_entry.get("fact_uuid"),
                        "domain": live_entry.get("domain", ""),
                        "fact_sha256": live_entry.get("fact_sha256", ""),
                        "summary_sha256": live_entry.get("summary_sha256", ""),
                        "valid_from_utc": live_entry.get("valid_from_utc", ""),
                        "invalid_after_utc": live_entry.get("invalid_after_utc"),
                        "rendered_text": live_entry.get("rendered_text", ""),
                        "line": live_entry.get("line", ""),
                    }
                )

    return None, changes


class Layer2SnapshotManager:
    """Reconcile live Layer-2 context against the conversation's frozen epoch snapshot."""

    def __init__(
        self,
        *,
        config: Layer2SnapshotConfig | None = None,
        logger_: Optional[logging.Logger] = None,
    ) -> None:
        self.config = config or Layer2SnapshotConfig()
        self.logger = logger_ or logger

    def reconcile(
        self,
        *,
        store: Any,
        conversation_id: Optional[str],
        latest_epoch: Optional[Mapping[str, Any]],
        agent_type: str,
        owner_canonical_user_id: Optional[str],
        request_timezone: Optional[str],
        sections: Mapping[str, str],
        coremem_rows: Sequence[Any],
        usermem_rows: Sequence[Any],
        bank_status: Mapping[str, BankReadStatus],
        min_summary_chars: int = 240,
        context_window_tokens: Optional[int] = None,
        is_top_level: bool = True,
        is_focused: bool = False,
        degraded_sections: Sequence[str] = (),
        max_cas_retries: int = 2,
    ) -> Layer2ReconcileResult:
        """Reconcile live Layer-2 inputs against durable epoch state with strict CAS and fail-safe scoping."""

        degraded_set = set(degraded_sections or ())
        can_persist, ephemeral_reason = self._persistence_eligibility(
            store=store,
            conversation_id=conversation_id,
            latest_epoch=latest_epoch,
            agent_type=agent_type,
            owner_canonical_user_id=owner_canonical_user_id,
            bank_status=bank_status,
            is_top_level=is_top_level,
            is_focused=is_focused,
            degraded_sections=degraded_set,
        )

        # If this is an overflow-degraded turn on an eligible conversation with a matching stored
        # snapshot, render that frozen snapshot minus the degraded sections without mutating the epoch.
        if (
            not can_persist
            and degraded_set
            and isinstance(latest_epoch, Mapping)
            and isinstance(latest_epoch.get("base_snapshot_json"), Mapping)
            and not latest_epoch.get("rebake_required")
            and self._snapshot_matches_scope(
                latest_epoch["base_snapshot_json"],
                agent_type=agent_type,
                owner_canonical_user_id=owner_canonical_user_id,
            )
        ):
            stored_doc = dict(latest_epoch["base_snapshot_json"])
            return Layer2ReconcileResult(
                snapshot_doc=stored_doc,
                snapshot_sha256=str(latest_epoch.get("base_snapshot_sha256") or canonical_snapshot_sha256(stored_doc)),
                snapshot_text=render_layer2_snapshot(stored_doc, exclude_sections=sorted(degraded_set)),
                deltas=list(latest_epoch.get("deltas") or []),
                delta_rev=int(latest_epoch.get("delta_rev") or 0),
                snapshot_revision=int(latest_epoch.get("snapshot_revision") or 0),
                context_epoch_id=latest_epoch.get("context_epoch_id"),
                rebaked=False,
                persisted=False,
                ephemeral_reason=ephemeral_reason,
            )

        if not can_persist:
            live_doc = self._build_live_doc(
                agent_type=agent_type,
                owner_canonical_user_id=owner_canonical_user_id,
                display_timezone=request_timezone,
                sections=sections,
                coremem_rows=coremem_rows,
                usermem_rows=usermem_rows,
                min_summary_chars=min_summary_chars,
            )
            return Layer2ReconcileResult(
                snapshot_doc=live_doc,
                snapshot_sha256=canonical_snapshot_sha256(live_doc),
                snapshot_text=render_layer2_snapshot(live_doc, exclude_sections=sorted(degraded_set)),
                deltas=[],
                delta_rev=0,
                snapshot_revision=0,
                context_epoch_id=(latest_epoch or {}).get("context_epoch_id") if isinstance(latest_epoch, Mapping) else None,
                rebaked=False,
                persisted=False,
                ephemeral_reason=ephemeral_reason,
            )

        # Eligible top-level, unfocused, undegraded turn with verified memory reads.
        delta_cap = self.config.effective_delta_cap(context_window_tokens)
        current_epoch: Optional[Mapping[str, Any]] = latest_epoch
        for attempt in range(max(1, int(max_cas_retries)) + 1):
            pinned_tz = self._pinned_timezone(current_epoch, fallback_timezone=request_timezone)
            live_doc = self._build_live_doc(
                agent_type=agent_type,
                owner_canonical_user_id=owner_canonical_user_id,
                display_timezone=pinned_tz,
                sections=sections,
                coremem_rows=coremem_rows,
                usermem_rows=usermem_rows,
                min_summary_chars=min_summary_chars,
            )
            live_sha = canonical_snapshot_sha256(live_doc)

            # Case 1: No active epoch yet -> create initial snapshot epoch with expected_epoch_id=None.
            if not isinstance(current_epoch, Mapping):
                try:
                    committed = store.commit_context_epoch(
                        conversation_id=str(conversation_id),
                        trigger="snapshot_init",
                        expected_epoch_id=None,
                        through_turn_index=0,
                        preserved_suffix_start_turn=1,
                        owner_canonical_user_id=owner_canonical_user_id,
                        base_snapshot_sha256=live_sha,
                        base_snapshot_json=live_doc,
                        delta_rev=0,
                        deltas=[],
                    )
                    return self._result_from_epoch(committed, rebaked=True, rebake_reason="snapshot_init")
                except ContextEpochConflictError:
                    current_epoch = store.get_latest_context_epoch(str(conversation_id))
                    continue

            epoch_id = str(current_epoch.get("context_epoch_id") or "")
            snap_rev = int(current_epoch.get("snapshot_revision") or 0)
            delta_rev = int(current_epoch.get("delta_rev") or 0)
            stored_doc = current_epoch.get("base_snapshot_json")
            stored_deltas = list(current_epoch.get("deltas") or [])

            # Case 2: Existing epoch has no frozen snapshot yet (upgraded legacy row or wiped by deletion/departure)
            # or explicitly requires a rebake.
            if not isinstance(stored_doc, Mapping) or bool(current_epoch.get("rebake_required")):
                reason = str(current_epoch.get("rebake_reason") or "snapshot_init")
                fresh_doc = self._build_live_doc(
                    agent_type=agent_type,
                    owner_canonical_user_id=owner_canonical_user_id,
                    display_timezone=request_timezone,
                    sections=sections,
                    coremem_rows=coremem_rows,
                    usermem_rows=usermem_rows,
                    min_summary_chars=min_summary_chars,
                )
                fresh_sha = canonical_snapshot_sha256(fresh_doc)
                try:
                    committed = store.commit_context_epoch(
                        conversation_id=str(conversation_id),
                        trigger="snapshot_rebake",
                        expected_epoch_id=epoch_id,
                        expected_snapshot_revision=snap_rev,
                        expected_delta_rev=delta_rev,
                        owner_canonical_user_id=owner_canonical_user_id,
                        base_snapshot_sha256=fresh_sha,
                        base_snapshot_json=fresh_doc,
                        delta_rev=0,
                        deltas=[],
                        in_place_snapshot_only=True,
                    )
                    return self._result_from_epoch(committed, rebaked=True, rebake_reason=reason)
                except ContextEpochConflictError:
                    current_epoch = store.get_latest_context_epoch(str(conversation_id))
                    continue

            # Case 3: Stored snapshot exists -> diff live state against (base + deltas).
            rebake_reason, delta_changes = _diff_against_effective(
                base_snapshot=stored_doc,
                deltas=stored_deltas,
                live_snapshot=live_doc,
                bank_status=bank_status,
            )

            # No changes -> reuse frozen snapshot and deltas byte-identically.
            if rebake_reason is None and not delta_changes:
                return self._result_from_epoch(current_epoch, rebaked=False)

            # Routine mid-epoch addition/edit within delta cap -> append bounded LWW delta.
            if rebake_reason is None and (delta_rev + 1) <= delta_cap:
                try:
                    updated = store.append_context_epoch_delta(
                        conversation_id=str(conversation_id),
                        context_epoch_id=epoch_id,
                        expected_snapshot_revision=snap_rev,
                        expected_delta_rev=delta_rev,
                        delta_entry={"changes": delta_changes},
                    )
                    return self._result_from_epoch(updated, rebaked=False)
                except ContextEpochConflictError:
                    current_epoch = store.get_latest_context_epoch(str(conversation_id))
                    continue

            # Explicit deletion/retraction, scope mismatch, or delta-cap overflow -> immediate clean rebake.
            effective_reason = rebake_reason or "delta_cap_overflow"
            fresh_doc = self._build_live_doc(
                agent_type=agent_type,
                owner_canonical_user_id=owner_canonical_user_id,
                display_timezone=request_timezone,
                sections=sections,
                coremem_rows=coremem_rows,
                usermem_rows=usermem_rows,
                min_summary_chars=min_summary_chars,
            )
            fresh_sha = canonical_snapshot_sha256(fresh_doc)
            try:
                committed = store.commit_context_epoch(
                    conversation_id=str(conversation_id),
                    trigger="snapshot_rebake",
                    expected_epoch_id=epoch_id,
                    expected_snapshot_revision=snap_rev,
                    expected_delta_rev=delta_rev,
                    owner_canonical_user_id=owner_canonical_user_id,
                    base_snapshot_sha256=fresh_sha,
                    base_snapshot_json=fresh_doc,
                    delta_rev=0,
                    deltas=[],
                    in_place_snapshot_only=True,
                )
                self.logger.info(
                    "Forced immediate Layer-2 snapshot rebake. event=layer2_snapshot_rebaked "
                    "conversation_id=%s context_epoch_id=%s reason=%s snapshot_sha256=%s",
                    conversation_id,
                    committed.get("context_epoch_id") or "-",
                    effective_reason,
                    fresh_sha[:16],
                )
                return self._result_from_epoch(committed, rebaked=True, rebake_reason=effective_reason)
            except ContextEpochConflictError:
                current_epoch = store.get_latest_context_epoch(str(conversation_id))
                continue

        # Exhausted CAS retries -> return clean ephemeral live snapshot rather than stalling the turn.
        self.logger.warning(
            "Layer-2 snapshot CAS retries exhausted; using ephemeral live snapshot for this turn. "
            "event=layer2_snapshot_cas_exhausted conversation_id=%s",
            conversation_id,
        )
        fallback_doc = self._build_live_doc(
            agent_type=agent_type,
            owner_canonical_user_id=owner_canonical_user_id,
            display_timezone=request_timezone,
            sections=sections,
            coremem_rows=coremem_rows,
            usermem_rows=usermem_rows,
            min_summary_chars=min_summary_chars,
        )
        return Layer2ReconcileResult(
            snapshot_doc=fallback_doc,
            snapshot_sha256=canonical_snapshot_sha256(fallback_doc),
            snapshot_text=render_layer2_snapshot(fallback_doc),
            deltas=[],
            delta_rev=0,
            snapshot_revision=0,
            context_epoch_id=(current_epoch or {}).get("context_epoch_id") if isinstance(current_epoch, Mapping) else None,
            rebaked=False,
            persisted=False,
            ephemeral_reason="cas_retries_exhausted",
        )

    @staticmethod
    def _build_live_doc(
        *,
        agent_type: str,
        owner_canonical_user_id: Optional[str],
        display_timezone: Optional[str],
        sections: Mapping[str, str],
        coremem_rows: Sequence[Any],
        usermem_rows: Sequence[Any],
        min_summary_chars: int,
    ) -> dict[str, Any]:
        return build_layer2_snapshot_document(
            agent_type=agent_type,
            owner_canonical_user_id=owner_canonical_user_id,
            display_timezone=display_timezone,
            sections=sections,
            coremem_facts=build_fact_entries(
                coremem_rows,
                bank=COREMEM_BANK,
                display_timezone_name=display_timezone,
                min_summary_chars=min_summary_chars,
            ),
            usermem_facts=build_fact_entries(
                usermem_rows,
                bank=USERMEM_BANK,
                display_timezone_name=display_timezone,
                min_summary_chars=min_summary_chars,
            ),
        )

    @staticmethod
    def _pinned_timezone(
        epoch: Optional[Mapping[str, Any]],
        *,
        fallback_timezone: Optional[str],
    ) -> Optional[str]:
        if isinstance(epoch, Mapping):
            stored = epoch.get("base_snapshot_json")
            if isinstance(stored, Mapping):
                tz = str(stored.get("display_timezone") or "").strip()
                if tz:
                    return tz
        return fallback_timezone

    @staticmethod
    def _snapshot_matches_scope(
        stored_doc: Mapping[str, Any],
        *,
        agent_type: str,
        owner_canonical_user_id: Optional[str],
    ) -> bool:
        stored_agent = str(stored_doc.get("agent_type") or "").strip()
        live_agent = str(agent_type or "").strip()
        if stored_agent and live_agent and stored_agent != live_agent:
            return False
        stored_owner = str(stored_doc.get("owner_canonical_user_id") or "").strip()
        live_owner = str(owner_canonical_user_id or "").strip()
        return stored_owner == live_owner

    def _persistence_eligibility(
        self,
        *,
        store: Any,
        conversation_id: Optional[str],
        latest_epoch: Optional[Mapping[str, Any]],
        agent_type: str,
        owner_canonical_user_id: Optional[str],
        bank_status: Mapping[str, BankReadStatus],
        is_top_level: bool,
        is_focused: bool,
        degraded_sections: set[str],
    ) -> tuple[bool, Optional[str]]:
        if not conversation_id:
            return False, "no_conversation_id"
        if not is_top_level:
            return False, "delegated_subtask"
        if is_focused:
            return False, "focused_turn"
        if degraded_sections:
            return False, "degraded_recovery_turn"
        if store is None or not callable(getattr(store, "commit_context_epoch", None)):
            return False, "store_unsupported"
        if bank_status.get(COREMEM_BANK) == "error" or bank_status.get(USERMEM_BANK) == "error":
            return False, "memory_read_error"
        if isinstance(latest_epoch, Mapping):
            stored_doc = latest_epoch.get("base_snapshot_json")
            if isinstance(stored_doc, Mapping):
                stored_agent = str(stored_doc.get("agent_type") or "").strip()
                live_agent = str(agent_type or "").strip()
                if stored_agent and live_agent and stored_agent != live_agent:
                    return False, "agent_type_mismatch"
                stored_owner = str(stored_doc.get("owner_canonical_user_id") or "").strip()
                live_owner = str(owner_canonical_user_id or "").strip()
                if stored_owner != live_owner:
                    return False, "owner_mismatch"
        return True, None

    @staticmethod
    def _result_from_epoch(
        epoch: Mapping[str, Any],
        *,
        rebaked: bool,
        rebake_reason: Optional[str] = None,
    ) -> Layer2ReconcileResult:
        doc = dict(epoch.get("base_snapshot_json") or {})
        sha = str(epoch.get("base_snapshot_sha256") or canonical_snapshot_sha256(doc))
        return Layer2ReconcileResult(
            snapshot_doc=doc,
            snapshot_sha256=sha,
            snapshot_text=render_layer2_snapshot(doc),
            deltas=list(epoch.get("deltas") or []),
            delta_rev=int(epoch.get("delta_rev") or 0),
            snapshot_revision=int(epoch.get("snapshot_revision") or 0),
            context_epoch_id=epoch.get("context_epoch_id"),
            rebaked=rebaked,
            rebake_reason=rebake_reason,
            persisted=True,
        )


__all__ = [
    "BankReadStatus",
    "DEFAULT_FRONTIER_MAX_DELTAS",
    "DEFAULT_SMALL_MODEL_MAX_DELTAS",
    "DEFAULT_SMALL_MODEL_WINDOW_THRESHOLD",
    "LAYER2_SNAPSHOT_SCHEMA_VERSION",
    "Layer2FactEntry",
    "Layer2ReconcileResult",
    "Layer2SnapshotConfig",
    "Layer2SnapshotManager",
    "ORDERED_LAYER2_SECTION_KEYS",
    "build_fact_entries",
    "build_layer2_snapshot_document",
    "canonical_snapshot_sha256",
    "consolidate_active_deltas",
    "render_context_deltas",
    "render_layer2_snapshot",
]
