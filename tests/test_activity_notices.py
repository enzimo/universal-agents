"""Tests for bounded deduplication in GatewayActivityNoticeCoordinator."""

from __future__ import annotations

from typing import Any

import pytest

from assistant_gateway.application.activity_notices import (
    GatewayActivityNoticeCoordinator,
    MAX_SEEN_EVENT_IDS,
)
from assistant_gateway.domain.sessions import SessionRecord


class _NullSource:
    enabled = True

    async def fetch_recent_activity(self) -> list[dict[str, Any]]:
        return []

    async def close(self) -> None:
        return None


def _session() -> SessionRecord:
    return SessionRecord(
        session_key="website:web-chat:default",
        session_alias=None,
        conversation_id="conv_1",
        last_task_id=None,
        manager_agent_id=None,
        channel_name="website",
        user_id="usr_alice",
        chat_id="web-chat",
        thread_id="default",
        status="active",
        created_at="2026-12-01T00:00:00+00:00",
        updated_at="2026-12-01T00:00:00+00:00",
    )


def _notice(event_id: str) -> dict[str, Any]:
    return {
        "activity_event_id": event_id,
        "activity_type": "plan_updated",
        "user_visible": True,
        "summary": f"Step {event_id}",
        "details": {"notice_type": "plan_progress"},
    }


def _coordinator(*, max_seen_event_ids: int | None = None) -> tuple[GatewayActivityNoticeCoordinator, list[str]]:
    emitted: list[str] = []

    async def emit_notice(*, text: str, session: SessionRecord) -> None:
        emitted.append(text)

    kwargs: dict[str, Any] = {
        "source": _NullSource(),
        "resolve_session": lambda _item: _session(),
        "emit_notice": emit_notice,
        "poll_interval_seconds": 1.0,
    }
    if max_seen_event_ids is not None:
        kwargs["max_seen_event_ids"] = max_seen_event_ids
    return GatewayActivityNoticeCoordinator(**kwargs), emitted


@pytest.mark.asyncio
async def test_seen_event_ids_stays_capped_at_default_10000_with_fifo_eviction() -> None:
    assert MAX_SEEN_EVENT_IDS == 10_000
    coordinator, emitted = _coordinator()

    total = MAX_SEEN_EVENT_IDS + 250
    delivered = await coordinator.deliver([_notice(f"ev_{index}") for index in range(total)])

    assert delivered == total
    assert len(emitted) == total
    assert len(coordinator._seen_event_ids) == MAX_SEEN_EVENT_IDS
    # Oldest 250 IDs were evicted in FIFO order.
    assert "ev_0" not in coordinator._seen_event_ids
    assert "ev_249" not in coordinator._seen_event_ids
    # Newest 10,000 IDs remain tracked and deduplicated.
    assert "ev_250" in coordinator._seen_event_ids
    assert f"ev_{total - 1}" in coordinator._seen_event_ids

    # Re-sending recent IDs is deduplicated; an evicted oldest ID is accepted again.
    emitted.clear()
    re_delivered = await coordinator.deliver([_notice("ev_250"), _notice(f"ev_{total - 1}"), _notice("ev_0")])
    assert re_delivered == 1
    assert emitted == ["Step ev_0"]
    assert len(coordinator._seen_event_ids) == MAX_SEEN_EVENT_IDS
    # Adding ev_0 back evicted the next oldest retained entry (ev_250).
    assert "ev_250" not in coordinator._seen_event_ids
    assert "ev_0" in coordinator._seen_event_ids


@pytest.mark.asyncio
async def test_seen_event_ids_fifo_does_not_refresh_order_on_duplicate_hit() -> None:
    coordinator, emitted = _coordinator(max_seen_event_ids=3)

    await coordinator.deliver([_notice("a"), _notice("b"), _notice("c")])
    # Duplicate "a" does not move "a" to the newest position (strict FIFO).
    assert await coordinator.deliver([_notice("a")]) == 0
    await coordinator.deliver([_notice("d")])

    assert list(coordinator._seen_event_ids) == ["b", "c", "d"]
    assert emitted == ["Step a", "Step b", "Step c", "Step d"]


@pytest.mark.asyncio
async def test_max_seen_event_ids_below_one_clamps_to_one() -> None:
    coordinator, _emitted = _coordinator(max_seen_event_ids=0)

    assert await coordinator.deliver([_notice("first"), _notice("first"), _notice("second")]) == 2
    assert list(coordinator._seen_event_ids) == ["second"]
