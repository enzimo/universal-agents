"""Root-scoped peer exchange ledger for Protocol 1.3 worker-to-worker exchanges.

Maintains a bounded, thread-safe in-memory ledger of peer ``task.question`` /
``task.answer`` exchanges keyed strictly by ``root_task_id``. Every entry is
discarded immediately when the root task closes so peer exchanges never spill
into future tasks or personal memory.

Design invariants:
- Thread-safe via ``threading.RLock`` for concurrent task handling.
- Bounded per-root (``max_entries_per_root=16``) and across roots
  (``max_roots=64`` LRU) so long-running hosts stay O(1) memory.
- Idempotent ``record_question`` and out-of-order-safe ``record_answer``:
  answers arriving before or after the question merge cleanly by
  ``(root_task_id, question_id)``.
- Every rendered snippet is credential-redacted, fence-neutralized, and wrapped
  inside ``<peer_exchange_ledger root_task_id="..." read_only="true">``.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
import re
import threading
from typing import Optional

from custom_agents.token_estimation import estimate_tokens
from custom_agents.turn_provenance import PEER_EXCHANGE_LEDGER_TAG, neutralize_fence_tags
from custom_agents.turn_work_notes import redact_coding_text
from custom_agents.verified_sender import sanitize_single_line_metadata
from ua_kernel.redaction import redact_text

DEFAULT_MAX_PEER_EXCHANGES_PER_ROOT = 16
DEFAULT_MAX_TRACKED_PEER_ROOTS = 64
DEFAULT_PEER_EXCHANGE_LEDGER_MAX_TOKENS = 280
_MAX_ENTRY_QUESTION_CHARS = 240
_MAX_ENTRY_ANSWER_CHARS = 280
_MAX_FINDING_REFS = 4
_ATTR_SAFE_RE = re.compile(r"[^a-zA-Z0-9_.:-]")


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _clean_peer_text(value: object, *, max_chars: int) -> str:
    raw = str(value or "").strip()
    if not raw:
        return ""
    redacted = redact_coding_text(redact_text(raw))
    neutralized = neutralize_fence_tags(redacted)
    return sanitize_single_line_metadata(neutralized, fallback="", max_chars=max_chars)


def _clean_attr_id(value: object, *, fallback: str = "unknown", max_chars: int = 128) -> str:
    cleaned = _ATTR_SAFE_RE.sub("", str(value or "").strip())
    return cleaned[:max_chars] if cleaned else fallback


def _clean_finding_refs(raw_refs: Sequence[object]) -> tuple[str, ...]:
    cleaned: list[str] = []
    seen: set[str] = set()
    for item in raw_refs:
        if len(cleaned) >= _MAX_FINDING_REFS:
            break
        if isinstance(item, dict):
            label = str(item.get("name") or item.get("sha256") or "").strip()
        else:
            label = str(item or "").strip()
        safe = _clean_peer_text(label, max_chars=64)
        if safe and safe not in seen:
            seen.add(safe)
            cleaned.append(safe)
    return tuple(cleaned)


@dataclass(frozen=True)
class PeerExchangeEntry:
    """One bounded peer question/answer exchange within a root task."""

    question_id: str
    root_task_id: str
    sender_agent_id: str
    sender_agent_type: str
    target_agent_id: str
    target_agent_type: str
    purpose: str
    topology: str
    question_text: str
    answer_text: Optional[str] = None
    responder_agent_id: Optional[str] = None
    responder_agent_type: Optional[str] = None
    finding_refs: tuple[str, ...] = ()
    recorded_at: str = ""
    answered_at: Optional[str] = None


class PeerExchangeLedger:
    """Lock-guarded, root-scoped peer exchange ledger discarded on root-task closure."""

    def __init__(
        self,
        *,
        max_entries_per_root: int = DEFAULT_MAX_PEER_EXCHANGES_PER_ROOT,
        max_roots: int = DEFAULT_MAX_TRACKED_PEER_ROOTS,
    ) -> None:
        self._max_entries_per_root = max(1, int(max_entries_per_root))
        self._max_roots = max(1, int(max_roots))
        self._lock = threading.RLock()
        self._roots: OrderedDict[str, OrderedDict[str, PeerExchangeEntry]] = OrderedDict()

    def _root_bucket(self, root_task_id: str) -> OrderedDict[str, PeerExchangeEntry]:
        bucket = self._roots.get(root_task_id)
        if bucket is None:
            bucket = OrderedDict()
            self._roots[root_task_id] = bucket
        self._roots.move_to_end(root_task_id)
        while len(self._roots) > self._max_roots:
            self._roots.popitem(last=False)
        return bucket

    def record_question(
        self,
        *,
        root_task_id: str,
        question_id: str,
        sender_agent_id: str,
        sender_agent_type: str,
        target_agent_id: str,
        target_agent_type: str,
        question_text: str,
        purpose: str = "input",
        topology: str = "all_peers",
        finding_refs: Sequence[object] = (),
        recorded_at: Optional[str] = None,
    ) -> Optional[PeerExchangeEntry]:
        """Idempotently record a peer question under ``root_task_id``."""

        clean_root = str(root_task_id or "").strip()
        clean_qid = str(question_id or "").strip()
        if not clean_root or not clean_qid:
            return None
        safe_q = _clean_peer_text(question_text, max_chars=_MAX_ENTRY_QUESTION_CHARS)
        safe_sender_id = _clean_peer_text(sender_agent_id, max_chars=64) or "peer"
        safe_sender_type = _clean_peer_text(sender_agent_type, max_chars=48) or "worker"
        safe_target_id = _clean_peer_text(target_agent_id, max_chars=64) or "peer"
        safe_target_type = _clean_peer_text(target_agent_type, max_chars=48) or "worker"
        safe_purpose = _clean_peer_text(purpose, max_chars=32) or "input"
        safe_topology = _clean_peer_text(topology, max_chars=32) or "all_peers"
        safe_refs = _clean_finding_refs(finding_refs)
        ts = str(recorded_at or "").strip() or _utc_now_iso()

        with self._lock:
            bucket = self._root_bucket(clean_root)
            existing = bucket.get(clean_qid)
            if existing is not None:
                # Preserve any out-of-order answer already recorded for this question_id.
                entry = PeerExchangeEntry(
                    question_id=clean_qid,
                    root_task_id=clean_root,
                    sender_agent_id=safe_sender_id,
                    sender_agent_type=safe_sender_type,
                    target_agent_id=safe_target_id,
                    target_agent_type=safe_target_type,
                    purpose=safe_purpose,
                    topology=safe_topology,
                    question_text=safe_q or existing.question_text,
                    answer_text=existing.answer_text,
                    responder_agent_id=existing.responder_agent_id,
                    responder_agent_type=existing.responder_agent_type,
                    finding_refs=safe_refs or existing.finding_refs,
                    recorded_at=existing.recorded_at or ts,
                    answered_at=existing.answered_at,
                )
            else:
                entry = PeerExchangeEntry(
                    question_id=clean_qid,
                    root_task_id=clean_root,
                    sender_agent_id=safe_sender_id,
                    sender_agent_type=safe_sender_type,
                    target_agent_id=safe_target_id,
                    target_agent_type=safe_target_type,
                    purpose=safe_purpose,
                    topology=safe_topology,
                    question_text=safe_q,
                    finding_refs=safe_refs,
                    recorded_at=ts,
                )
            bucket[clean_qid] = entry
            bucket.move_to_end(clean_qid)
            while len(bucket) > self._max_entries_per_root:
                bucket.popitem(last=False)
            return entry

    def record_answer(
        self,
        *,
        root_task_id: str,
        question_id: str,
        answer_text: str,
        responder_agent_id: str,
        responder_agent_type: Optional[str] = None,
        topology: Optional[str] = None,
        finding_refs: Sequence[object] = (),
        answered_at: Optional[str] = None,
    ) -> Optional[PeerExchangeEntry]:
        """Idempotently record a peer answer, safe even if it arrives before record_question."""

        clean_root = str(root_task_id or "").strip()
        clean_qid = str(question_id or "").strip()
        if not clean_root or not clean_qid:
            return None
        safe_ans = _clean_peer_text(answer_text, max_chars=_MAX_ENTRY_ANSWER_CHARS)
        safe_resp_id = _clean_peer_text(responder_agent_id, max_chars=64) or "peer"
        safe_resp_type = _clean_peer_text(responder_agent_type, max_chars=48) or ""
        safe_refs = _clean_finding_refs(finding_refs)
        ts = str(answered_at or "").strip() or _utc_now_iso()

        with self._lock:
            bucket = self._root_bucket(clean_root)
            existing = bucket.get(clean_qid)
            if existing is not None:
                merged_refs = tuple(dict.fromkeys((*existing.finding_refs, *safe_refs)))[:_MAX_FINDING_REFS]
                entry = PeerExchangeEntry(
                    question_id=clean_qid,
                    root_task_id=clean_root,
                    sender_agent_id=existing.sender_agent_id,
                    sender_agent_type=existing.sender_agent_type,
                    target_agent_id=existing.target_agent_id or safe_resp_id,
                    target_agent_type=existing.target_agent_type or safe_resp_type or "worker",
                    purpose=existing.purpose,
                    topology=existing.topology or _clean_peer_text(topology, max_chars=32) or "all_peers",
                    question_text=existing.question_text,
                    answer_text=safe_ans,
                    responder_agent_id=safe_resp_id,
                    responder_agent_type=safe_resp_type or existing.target_agent_type or "worker",
                    finding_refs=merged_refs,
                    recorded_at=existing.recorded_at,
                    answered_at=ts,
                )
            else:
                entry = PeerExchangeEntry(
                    question_id=clean_qid,
                    root_task_id=clean_root,
                    sender_agent_id="peer",
                    sender_agent_type="worker",
                    target_agent_id=safe_resp_id,
                    target_agent_type=safe_resp_type or "worker",
                    purpose="input",
                    topology=_clean_peer_text(topology, max_chars=32) or "all_peers",
                    question_text="",
                    answer_text=safe_ans,
                    responder_agent_id=safe_resp_id,
                    responder_agent_type=safe_resp_type or "worker",
                    finding_refs=safe_refs,
                    recorded_at=ts,
                    answered_at=ts,
                )
            bucket[clean_qid] = entry
            bucket.move_to_end(clean_qid)
            while len(bucket) > self._max_entries_per_root:
                bucket.popitem(last=False)
            return entry

    def close_root_task(self, root_task_id: str) -> int:
        """Discard all peer exchanges for ``root_task_id`` immediately upon root closure."""

        clean_root = str(root_task_id or "").strip()
        if not clean_root:
            return 0
        with self._lock:
            removed = self._roots.pop(clean_root, None)
            return len(removed) if removed is not None else 0

    def get_entries(self, root_task_id: str) -> tuple[PeerExchangeEntry, ...]:
        """Return a thread-safe chronological snapshot of peer exchanges for ``root_task_id``."""

        clean_root = str(root_task_id or "").strip()
        if not clean_root:
            return ()
        with self._lock:
            bucket = self._roots.get(clean_root)
            return tuple(bucket.values()) if bucket else ()

    def has_entries(self, root_task_id: str) -> bool:
        clean_root = str(root_task_id or "").strip()
        if not clean_root:
            return False
        with self._lock:
            bucket = self._roots.get(clean_root)
            return bool(bucket)

    def tracked_root_ids(self) -> tuple[str, ...]:
        with self._lock:
            return tuple(self._roots.keys())

    def render_peer_exchange_ledger(
        self,
        root_task_id: str,
        *,
        max_tokens: int = DEFAULT_PEER_EXCHANGE_LEDGER_MAX_TOKENS,
        estimate_tokens_fn: Optional[Callable[[str], int]] = None,
    ) -> str:
        """Render a bounded, redacted, structurally fenced peer exchange ledger for one root task."""

        entries = self.get_entries(root_task_id)
        if not entries:
            return ""
        estimator = estimate_tokens_fn or estimate_tokens
        budget = max(48, int(max_tokens or DEFAULT_PEER_EXCHANGE_LEDGER_MAX_TOKENS))
        safe_root = _clean_attr_id(root_task_id)
        open_tag = f'<{PEER_EXCHANGE_LEDGER_TAG} root_task_id="{safe_root}" read_only="true">'
        close_tag = f"</{PEER_EXCHANGE_LEDGER_TAG}>"

        formatted_lines: list[str] = []
        for entry in entries:
            parts: list[str] = [
                f"- [{entry.question_id}] {entry.sender_agent_type}({entry.sender_agent_id})"
                f" -> {entry.target_agent_type}({entry.target_agent_id}) [{entry.purpose}]"
            ]
            if entry.question_text:
                parts.append(f"Q: {_clean_peer_text(entry.question_text, max_chars=_MAX_ENTRY_QUESTION_CHARS)}")
            if entry.answer_text is not None:
                parts.append(f"A: {_clean_peer_text(entry.answer_text, max_chars=_MAX_ENTRY_ANSWER_CHARS)}")
            else:
                parts.append("A: (pending)")
            if entry.finding_refs:
                parts.append(f"refs: {', '.join(entry.finding_refs)}")
            formatted_lines.append(" | ".join(parts))

        # Keep the most recent entries first when the budget is tight, preserving chronological order.
        selected_rev: list[str] = []
        for line in reversed(formatted_lines):
            candidate_lines = [line, *reversed(selected_rev)]
            candidate_doc = "\n".join([open_tag, *candidate_lines, close_tag])
            if estimator(candidate_doc) <= budget:
                selected_rev.append(line)
                continue
            if not selected_rev:
                # Fit at least a clipped version of the newest entry when budget is very small.
                max_line_chars = max(40, (budget - estimator(f"{open_tag}\n{close_tag}") - 4) * 3)
                clipped = line[:max_line_chars].rstrip() + "…" if len(line) > max_line_chars else line
                selected_rev.append(clipped)
            break

        selected = list(reversed(selected_rev))
        if not selected:
            return ""
        body = neutralize_fence_tags("\n".join(selected))
        return f"{open_tag}\n{body}\n{close_tag}"


__all__ = [
    "DEFAULT_MAX_PEER_EXCHANGES_PER_ROOT",
    "DEFAULT_MAX_TRACKED_PEER_ROOTS",
    "DEFAULT_PEER_EXCHANGE_LEDGER_MAX_TOKENS",
    "PeerExchangeEntry",
    "PeerExchangeLedger",
]
