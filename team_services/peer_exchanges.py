"""Team-services colleague-exchange metadata recorder for Phase 7 peer topologies (11A.2).

When two workers exchange a direct ``task.question`` / ``task.answer`` under
``same_type_peers`` or ``all_peers``, no lead turn is needed, but the lead still knows:
team services record each exchange as a privacy-preserving ``colleague_exchange``
``ledger.fact`` (who asked whom, about which task, and whether it was asked, answered,
or closed). Message text and finding blob content stay strictly between the two workers.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from threading import Lock
from typing import Any, Callable, Literal, Optional
import uuid

ExchangeState = Literal["asked", "answered", "closed"]


@dataclass(frozen=True)
class ColleagueExchangeRecord:
    """Metadata-only summary of one sideways peer exchange."""

    question_id: str
    root_task_id: str
    task_id: str
    asker: str
    answerer: str
    topology: str
    state: ExchangeState
    updated_at: str


def build_colleague_exchange_fact(
    *,
    question_id: str,
    root_task_id: str,
    asker: str,
    answerer: str,
    state: ExchangeState,
    fact_id: Optional[str] = None,
) -> dict[str, Any]:
    """Build a Protocol 1 ``ledger.fact`` body of type ``colleague_exchange``.

    Carries only metadata (never question text, answer text, or finding content).
    """

    fid = fact_id or f"fact_peer_{question_id}_{state}_{uuid.uuid4().hex[:8]}"
    return {
        "fact_id": fid,
        "task_id": root_task_id,
        "fact": {
            "type": "colleague_exchange",
            "question_id": question_id,
            "asker": asker,
            "answerer": answerer,
            "state": state,
        },
    }


class PeerExchangeRecorder:
    """Thread-safe recorder emitting ``colleague_exchange`` ledger facts for the top lead."""

    def __init__(
        self,
        *,
        clock: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
    ) -> None:
        self._clock = clock
        self._lock = Lock()
        self._exchanges: dict[str, ColleagueExchangeRecord] = {}

    def record_exchange(
        self,
        *,
        question_id: str,
        root_task_id: str,
        task_id: str,
        asker: str,
        answerer: str,
        topology: str,
        state: ExchangeState,
        fact_id: Optional[str] = None,
    ) -> tuple[ColleagueExchangeRecord, dict[str, Any]]:
        """Record or update one peer exchange and return ``(record, ledger_fact_body)``."""

        now_iso = self._clock().isoformat()
        rec = ColleagueExchangeRecord(
            question_id=question_id,
            root_task_id=root_task_id,
            task_id=task_id,
            asker=asker,
            answerer=answerer,
            topology=topology,
            state=state,
            updated_at=now_iso,
        )
        with self._lock:
            self._exchanges[question_id] = rec
        fact = build_colleague_exchange_fact(
            question_id=question_id,
            root_task_id=root_task_id,
            asker=asker,
            answerer=answerer,
            state=state,
            fact_id=fact_id,
        )
        return rec, fact

    def get(self, question_id: str) -> Optional[ColleagueExchangeRecord]:
        with self._lock:
            return self._exchanges.get(question_id)

    def for_root_task(self, root_task_id: str) -> list[ColleagueExchangeRecord]:
        with self._lock:
            return [r for r in self._exchanges.values() if r.root_task_id == root_task_id]


__all__ = [
    "ColleagueExchangeRecord",
    "ExchangeState",
    "PeerExchangeRecorder",
    "build_colleague_exchange_fact",
]
