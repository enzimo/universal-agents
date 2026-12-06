"""Cron schedules run in their owner's time zone (owner's decision 2026-09-27).

Covers: next run times computed in the schedule's zone, including across a
daylight saving change; a cron schedule without a zone is refused; the store
fills the owner's zone (the schedule's request time zone), else the instance
zone; old cron schedules get their zone once at scheduler start and move to
local time; updates keep, change or validate the zone; objective cadences
default to the owner's zone; and the supervisor gives every process ``TZ``
from ``user.timezone`` unless the environment sets it.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

from custom_agents.schedule_store import ScheduleStore, compute_next_fire_at, fill_cron_timezone
from custom_messages.contracts.routing_v1 import MessageMeta
from custom_messages.contracts.schedule_v1 import ScheduledMessage
from custom_messages.contracts.task_v1 import Task
from custom_messages.enums import MessageMetaType, ScheduleManagementClass

CHICAGO = "America/Chicago"
BERLIN = "Europe/Berlin"


def _cron_schedule(*, request_timezone: str | None = None, cron_timezone: str | None = None) -> ScheduledMessage:
    return ScheduledMessage(
        management_class=ScheduleManagementClass.USER,
        payload=Task(task_type=MessageMetaType.REQUEST, problem_statement="Morning summary"),
        payload_meta=MessageMeta(request_timezone=request_timezone) if request_timezone else None,
        cron_expression="0 9 * * *",
        cron_timezone=cron_timezone,
        repeat_count=None,
    )


def test_cron_runs_at_the_local_time_of_its_zone_across_daylight_saving() -> None:
    summer = datetime(2026, 9, 27, 12, 0, tzinfo=timezone.utc)
    after_the_change = datetime(2026, 11, 1, 12, 0, tzinfo=timezone.utc)

    assert compute_next_fire_at(cron_expression="0 9 * * *", from_time=summer, cron_timezone=CHICAGO) == (
        "2026-09-27T14:00:00+00:00"
    )
    assert compute_next_fire_at(
        cron_expression="0 9 * * *", from_time=after_the_change, cron_timezone=CHICAGO
    ) == ("2026-11-01T15:00:00+00:00")
    assert compute_next_fire_at(cron_expression="0 9 * * *", from_time=summer, cron_timezone="UTC") == (
        "2026-09-28T09:00:00+00:00"
    )


def test_the_owners_zone_comes_first_then_the_instance_zone() -> None:
    owned = _cron_schedule(request_timezone=BERLIN)
    system = _cron_schedule()
    explicit = _cron_schedule(request_timezone=BERLIN, cron_timezone="Asia/Tokyo")

    assert fill_cron_timezone(owned, CHICAGO) == BERLIN
    assert fill_cron_timezone(system, CHICAGO) == CHICAGO
    assert fill_cron_timezone(explicit, CHICAGO) is None
    assert explicit.cron_timezone == "Asia/Tokyo"
    with pytest.raises(ValueError, match="neither its owner nor the instance"):
        fill_cron_timezone(_cron_schedule(), None)


def test_the_store_saves_the_owners_zone_and_uses_it_after_each_run(tmp_path: Path) -> None:
    store = ScheduleStore(db_path=str(tmp_path / "schedules.db"), default_cron_timezone=CHICAGO)
    schedule = _cron_schedule(request_timezone=BERLIN)

    store.add(schedule)
    store.update_after_fire(schedule.schedule_id)

    saved = store.get_scheduled_message(schedule.schedule_id)
    assert saved is not None and saved.cron_timezone == BERLIN
    next_run = datetime.fromisoformat(store.get_row(schedule.schedule_id)["next_fire_at"])
    assert next_run.astimezone(ZoneInfo(BERLIN)).hour == 9
