"""Per-peer federation and team-link quota enforcement and peer person validation.

Enforces the three quota dimensions defined in Protocol 1.2 agreements and team links:
- ``messages_per_hour``: sliding 3600-second message counter per peer installation (or team link).
- ``max_queued_bytes``: outstanding queued payload bytes attributed to the peer.
- ``max_dead_letter_copies``: retained dead-letter copies attributed to the peer.

Also validates ``work_context.peer_person`` on cross-installation tasks so a peer
installation can never assert a person identity belonging to a third installation.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from threading import Lock
from typing import Any, Callable, Mapping, Optional

from custom_messages.wire.trust import FederationQuotas


@dataclass(frozen=True)
class QuotaDecision:
    allowed: bool
    reason: Optional[str] = None
    metric: Optional[str] = None
    current: int = 0
    limit: int = 0


class FederationQuotaTracker:
    """Thread-safe sliding-window quota enforcer keyed by peer installation or team-link id."""

    def __init__(self, *, clock: Callable[[], datetime] = lambda: datetime.now(timezone.utc)) -> None:
        self._clock = clock
        self._lock = Lock()
        self._message_times: dict[str, deque[datetime]] = {}
        self._queued_bytes: dict[str, int] = {}
        self._dlq_copies: dict[str, int] = {}

    def _prune_window(self, key: str, now: datetime) -> deque[datetime]:
        bucket = self._message_times.setdefault(key, deque())
        cutoff = now - timedelta(hours=1)
        while bucket and bucket[0] <= cutoff:
            bucket.popleft()
        return bucket

    def admit_message(
        self,
        peer_key: str,
        *,
        quotas: FederationQuotas,
        payload_bytes: int,
        now: Optional[datetime] = None,
    ) -> QuotaDecision:
        """Check and record one inbound durable message against ``messages_per_hour`` and ``max_queued_bytes``."""

        ts = self._clock() if now is None else now
        size = max(0, int(payload_bytes))
        with self._lock:
            bucket = self._prune_window(peer_key, ts)
            if len(bucket) >= quotas.messages_per_hour:
                return QuotaDecision(
                    allowed=False,
                    reason="quota_exceeded",
                    metric="messages_per_hour",
                    current=len(bucket),
                    limit=quotas.messages_per_hour,
                )
            current_bytes = self._queued_bytes.get(peer_key, 0)
            if current_bytes + size > quotas.max_queued_bytes:
                return QuotaDecision(
                    allowed=False,
                    reason="quota_exceeded",
                    metric="max_queued_bytes",
                    current=current_bytes + size,
                    limit=quotas.max_queued_bytes,
                )
            bucket.append(ts)
            self._queued_bytes[peer_key] = current_bytes + size
            return QuotaDecision(
                allowed=True,
                metric="messages_per_hour",
                current=len(bucket),
                limit=quotas.messages_per_hour,
            )

    def release_queued_bytes(self, peer_key: str, payload_bytes: int) -> int:
        """Decrement queued byte counter once a peer message is completed or dropped."""

        size = max(0, int(payload_bytes))
        with self._lock:
            remaining = max(0, self._queued_bytes.get(peer_key, 0) - size)
            self._queued_bytes[peer_key] = remaining
            return remaining

    def admit_dead_letter(self, peer_key: str, *, quotas: FederationQuotas) -> QuotaDecision:
        """Check and record one dead-letter copy against ``max_dead_letter_copies``."""

        with self._lock:
            current = self._dlq_copies.get(peer_key, 0)
            if current >= quotas.max_dead_letter_copies:
                return QuotaDecision(
                    allowed=False,
                    reason="quota_exceeded",
                    metric="max_dead_letter_copies",
                    current=current,
                    limit=quotas.max_dead_letter_copies,
                )
            self._dlq_copies[peer_key] = current + 1
            return QuotaDecision(
                allowed=True,
                metric="max_dead_letter_copies",
                current=current + 1,
                limit=quotas.max_dead_letter_copies,
            )

    def release_dead_letter(self, peer_key: str, count: int = 1) -> int:
        with self._lock:
            remaining = max(0, self._dlq_copies.get(peer_key, 0) - max(0, int(count)))
            self._dlq_copies[peer_key] = remaining
            return remaining

    def snapshot(self, peer_key: str, *, now: Optional[datetime] = None) -> dict[str, int]:
        ts = self._clock() if now is None else now
        with self._lock:
            bucket = self._message_times.get(peer_key)
            if bucket is not None:
                cutoff = ts - timedelta(hours=1)
                while bucket and bucket[0] <= cutoff:
                    bucket.popleft()
                messages_in_last_hour = len(bucket)
            else:
                messages_in_last_hour = 0
            return {
                "messages_in_last_hour": messages_in_last_hour,
                "queued_bytes": self._queued_bytes.get(peer_key, 0),
                "dead_letter_copies": self._dlq_copies.get(peer_key, 0),
            }


def validate_peer_person_ref(
    peer_person: Optional[Mapping[str, Any]],
    *,
    expected_installation: str,
) -> Optional[str]:
    """Verify ``work_context.peer_person`` matches the verified peer frame's ``issuer.installation``."""

    if peer_person is None:
        return None
    if not isinstance(peer_person, Mapping):
        return "peer_person must be a mapping with installation and person_ref."
    raw_inst = peer_person.get("installation")
    raw_person_ref = peer_person.get("person_ref")
    if not isinstance(raw_inst, str) or not isinstance(raw_person_ref, str):
        return "peer_person must include both installation and person_ref."
    claimed_inst = raw_inst.strip()
    person_ref = raw_person_ref.strip()
    if not claimed_inst or not person_ref:
        return "peer_person must include both installation and person_ref."
    if claimed_inst != expected_installation:
        return (
            f"peer_person.installation ({claimed_inst!r}) must match verified issuer installation "
            f"({expected_installation!r})."
        )
    return None


__all__ = [
    "FederationQuotaTracker",
    "QuotaDecision",
    "validate_peer_person_ref",
]
