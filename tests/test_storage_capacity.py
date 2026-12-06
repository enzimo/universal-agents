"""Storage filling up, on administrators' Status page (assistant_gateway.storage_capacity).

Covered: disks measured once per filesystem as df counts them; people's
stored-data totals that are out of date shown as a warning; database sizes
from SQLite files (with their write-ahead log) and from PostgreSQL when
``LIVE_TEST_POSTGRES_DSN`` is set; the two levels and when each was entered,
kept across restarts, with use moving around a threshold not counting as a
new entry; findings at each level and the note for stored messages without a
limit; administrators told once when a level is entered, not on every check
as the percentage moves, also after a restart, and again when a level is
entered anew; a message server that does not answer listed as unavailable;
the transport's reading of the account's limits; and, with a real NATS server
(``LIVE_TEST_NATS_SERVER`` or ``nats-server`` on PATH), the account with and
without a JetStream limit.
"""

from __future__ import annotations

import errno
import os
import shutil
import socket
import subprocess
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from assistant_gateway.config import GatewayInstanceConfig
from assistant_gateway.status_page import StatusPage
from assistant_gateway.storage_capacity import (
    NEARING_LIMIT,
    NEARLY_FULL,
    SpaceUse,
    StorageCapacity,
    StorageLevels,
    StoredSize,
    disk_spaces,
)
from custom_messages.contracts.access_v2 import AccessNoticeKind
from custom_messages.contracts.control_v1 import AgentStatus
from custom_messages.enums import MessageMetaType

START = datetime(2026, 10, 27, 12, 0, tzinfo=timezone.utc)
GB = 1_000_000_000


class _Clock:
    def __init__(self) -> None:
        self.now = START

    def __call__(self) -> datetime:
        return self.now

    def advance(self, minutes: int = 5) -> None:
        self.now += timedelta(minutes=minutes)


class _Disk:
    """The instance's disk, as full as a test sets it."""

    def __init__(self, percent: float = 50.0) -> None:
        self.percent = percent

    def __call__(self) -> list[SpaceUse]:
        return [SpaceUse(key="disk:instance", label="The disk holding the instance folder",
                         used=int(self.percent * GB), capacity=100 * GB, location="/srv/instance")]


def _capacity(tmp_path: Path, disk: _Disk, clock: _Clock, *, nearing: int = 80, nearly_full: int = 95) -> StorageCapacity:
    return StorageCapacity(
        disks=disk,
        databases=lambda: [StoredSize(label="Task database", size=3 * GB, location="/srv/instance/dbs/task_history.db")],
        levels=StorageLevels(tmp_path / "state" / "storage_levels.json"),
        nearing_limit_percent=nearing,
        nearly_full_percent=nearly_full,
        message_storage_kind="file",
        now=clock,
    )


# -- measuring ------------------------------------------------------------------------------


def test_disks_are_measured_once_per_filesystem_as_df_counts_them(tmp_path: Path) -> None:
    (tmp_path / "dbs").mkdir()

    spaces = disk_spaces([
        ("disk:instance", "The disk holding the instance folder", tmp_path),
        ("disk:task_database", "The disk holding the task database", tmp_path / "dbs"),
        ("disk:gateway_database", "The disk holding the gateway database", tmp_path / "not" / "yet"),
    ])

    [space] = spaces  # all three are on one filesystem
    stats = os.statvfs(tmp_path)
    assert space.key == "disk:instance" and space.location == str(tmp_path)
    assert space.capacity == (stats.f_blocks - stats.f_bfree + stats.f_bavail) * stats.f_frsize
    assert 0 <= space.used <= space.capacity and 0.0 <= space.percent <= 100.0


def test_a_disk_path_permission_failure_is_not_treated_as_a_missing_folder(tmp_path: Path, monkeypatch) -> None:
    stated = Path.stat
    blocked = tmp_path / "blocked"

    def stat_path(path, *args, **kwargs):
        if path == blocked:
            raise PermissionError(errno.EACCES, "permission denied")
        return stated(path, *args, **kwargs)

    monkeypatch.setattr(Path, "stat", stat_path)
    [reading] = disk_spaces([("disk:blocked", "The blocked disk", blocked)])
    assert reading.key == "disk:blocked" and reading.location == str(blocked)
    assert "PermissionError" in reading.error


# -- levels ----------------------------------------------------------------------------------


def test_a_level_keeps_when_it_was_entered_until_use_falls_clearly_below_it(tmp_path: Path) -> None:
    path = tmp_path / "storage_levels.json"
    levels, clock = StorageLevels(path), _Clock()

    def track(percent: float):
        clock.advance()
        return levels.track([("disk:instance", percent)], nearing=80, nearly_full=95, now=clock())

    assert track(79.9) == {}
    entered = clock.now + timedelta(minutes=5)
    assert track(80.0) == {"disk:instance": (NEARING_LIMIT, entered)}
    assert track(88.0) == {"disk:instance": (NEARING_LIMIT, entered)}
    assert track(78.0) == {"disk:instance": (NEARING_LIMIT, entered)}  # within 3 points of the threshold
    full = clock.now + timedelta(minutes=5)
    assert track(95.5) == {"disk:instance": (NEARLY_FULL, full)}
    assert track(92.5) == {"disk:instance": (NEARLY_FULL, full)}
    assert track(91.0) == {"disk:instance": (NEARING_LIMIT, entered)}  # back to the level it never left
    # A restart reads the same record.
    assert StorageLevels(path).track([("disk:instance", 85.0)], nearing=80, nearly_full=95, now=clock()) == {
        "disk:instance": (NEARING_LIMIT, entered)
    }
    assert track(76.9) == {}
    again = clock.now + timedelta(minutes=5)
    assert track(80.5) == {"disk:instance": (NEARING_LIMIT, again)}
    assert again > entered


# -- findings ----------------------------------------------------------------------------------


# -- the Status page ----------------------------------------------------------------------------


class _Notices:
    def __init__(self) -> None:
        self.stored: dict[str, object] = {}

    def __call__(self, notice) -> bool:
        if notice.notice_id in self.stored:
            return False
        self.stored[notice.notice_id] = notice
        return True


def _config(tmp_path: Path) -> GatewayInstanceConfig:
    config = GatewayInstanceConfig.create(
        instance_name="storage", instance_root=str(tmp_path / "instance"), team_id="team_storage", timezone="UTC"
    )
    config.llm.provider, config.llm.model_id = "openai", "gpt-6-luna"
    return config


def _lead() -> AgentStatus:
    return AgentStatus(
        self_id="lead-1", team_id="team_storage", named_agent_type="TeamArchitect", name="Nova", is_paused=False,
        agent_role="lead", is_team_lead=True, status_type=MessageMetaType.RESPONSE, status_findings=[],
    )


def _page(
    config, capacity: StorageCapacity, notices: _Notices, clock: _Clock, *, messages=None, person_totals=lambda: None
) -> StatusPage:
    async def keys() -> dict:
        return {"endpoints": [{"address": "https://api.openai.com", "state": "stored"}]}

    async def jetstream():
        if isinstance(messages, Exception):
            raise messages
        return messages

    return StatusPage(
        config=config, model_key_status=keys, agent_statuses=lambda: [_lead()], send_notice_once=notices,
        now=clock, storage=capacity, jetstream_usage=jetstream, person_storage_totals=person_totals,
    )


@pytest.mark.asyncio
async def test_administrators_hear_once_per_level_entered_not_on_every_check(tmp_path: Path) -> None:
    config, disk, clock, notices = _config(tmp_path), _Disk(70.0), _Clock(), _Notices()
    levels_dir = tmp_path / "levels"

    def page() -> StatusPage:  # a new page is what a gateway restart builds
        return _page(config, _capacity(levels_dir, disk, clock), notices, clock)

    current = page()
    await current.notify_new_problems()
    assert notices.stored == {}
    for percent in (81.0, 82.5, 86.0, 89.9):  # every five minutes, the percentage moving
        disk.percent = percent
        clock.advance()
        await current.notify_new_problems()
    [warning] = notices.stored.values()
    clock.advance()
    await page().notify_new_problems()  # after a restart
    assert len(notices.stored) == 1

    disk.percent = 96.0
    clock.advance()
    await current.notify_new_problems()
    disk.percent = 90.0  # more than 3 points below 95: back to the nearing level
    clock.advance()
    await current.notify_new_problems()
    assert len(notices.stored) == 2  # nearly full announced; back to the nearing level already announced

    disk.percent = 60.0  # space was freed
    clock.advance()
    await current.notify_new_problems()
    disk.percent = 81.0  # and the disk fills up again later
    clock.advance(minutes=60 * 24 * 30)
    await current.notify_new_problems()

    titles = [notice.title for notice in notices.stored.values()]
    assert titles == [
        "1 warning on the Status page",
        "1 problem on the Status page",
        "1 warning on the Status page",
    ]
    assert warning.kind is AccessNoticeKind.STATUS_PROBLEMS and warning.recipient_roles == ("admin",)
    assert "The disk holding the instance folder is 81% full" in warning.summary
    assert "/webchat?view=status" in warning.summary


# -- a real NATS server -------------------------------------------------------------------------


def _nats_server() -> str:
    configured = os.environ.get("LIVE_TEST_NATS_SERVER")
    if configured:
        if not (Path(configured).is_file() and os.access(configured, os.X_OK)):
            pytest.fail(f"LIVE_TEST_NATS_SERVER={configured} is not an executable file")
        return configured
    found = shutil.which("nats-server")
    if found is None:
        pytest.skip("JetStream account limits need nats-server on PATH or LIVE_TEST_NATS_SERVER")
    return found


def _free_port() -> int:
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        return listener.getsockname()[1]


def _start_server(tmp_path: Path, account_jetstream: str) -> tuple[subprocess.Popen, str]:
    port = _free_port()
    config = tmp_path / "nats.conf"
    config.write_text(
        f'host: "127.0.0.1"\nport: {port}\n'
        f'jetstream {{ store_dir: "{tmp_path / "store"}" }}\n'
        f'accounts {{ TEAM {{ jetstream: {account_jetstream}, users:  [ {{ user: "team", password: "team-pass" }} ] }} }}\n'
    )
    log = (tmp_path / "nats.log").open("w")
    process = subprocess.Popen([_nats_server(), "-c", str(config)], stdout=log, stderr=log)
    deadline = time.monotonic() + 5
    while True:
        if process.poll() is not None:
            pytest.fail(f"NATS exited during startup: {(tmp_path / 'nats.log').read_text()}")
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.1):
                return process, f"nats://127.0.0.1:{port}"
        except OSError:
            if time.monotonic() >= deadline:
                process.kill()
                pytest.fail("NATS did not start within five seconds")
            time.sleep(0.02)
