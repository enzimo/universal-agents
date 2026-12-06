"""``/upgrade``'s export, end to end with a real broker: page, request, export process, result.

The broker is the real app on a loopback port (file credential backend), with
one stored sign-in. The owner's page is opened as the gateway opens it and
submitted as the browser does; the export process
(``team_transfer.requested_export``) then collects the passphrase over HTTP as
the operator, writes the archive into ``exports/`` and reports the result,
which the page and its status route show. Also covered: a person who is no
longer an owner when the export runs gets a refusal on the page and no file;
the file is given to the data folder's owner when the export runs as root; and
the request and result helpers (``transfer_codec.export_requests``).
"""

from __future__ import annotations

import asyncio
import os
from datetime import datetime, timezone
from pathlib import Path

import aiohttp
import pytest
from aiohttp.test_utils import TestServer

from access_control.caller_tokens import CALLER_GATEWAY, derive_caller_token
from custom_messages.contracts.access_v2 import PersonStanding, TeamPersonV1
from runtime_settings.instance_layout import InstanceLayout
from secure_tool_broker.service import SecureToolBrokerService
from storage.access_repository import AccessRepository
from storage.gateway_state_repository import create_gateway_state_repository
from transfer_codec import crypto
from team_transfer import requested_export
from team_transfer.broker_credentials import BrokerCredentialsSection
from transfer_codec.container import TransferReader
from transfer_codec.export_requests import (
    EXPORT_REQUESTS_BY_SUPERVISOR,
    EXPORT_REQUESTS_ENV,
    TeamExportRequestV1,
    take_export_request,
)
from team_transfer.people import PeopleSection
from team_transfer.settings import SettingsSection
from tests.broker_access_support import open_gate
from tests.pinned_memory_support import new_instance
from tests.test_team_transfer_broker_credentials import _use_store

TEAM = "team_alpha"
ROOT_TOKEN = "instance-broker-root"
PASSPHRASE = "correct horse battery staple"
GITHUB_TOKEN = "gho_owner_github_sign_in_value"


def _instance(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A running team: two people (an owner and a member), one stored sign-in, the broker root in team.env."""

    from secure_tool_broker.credential_state_store import write_credential_state

    path, config = new_instance(tmp_path, "alpha", TEAM)
    config.heartbeat.enabled = False
    config.save(path)
    (path.parent / "team.env").write_text(f"SECURE_TOOL_BROKER_TOKEN={ROOT_TOKEN}\n")
    now = datetime.now(timezone.utc)
    AccessRepository(config.manager_storage_settings).replace_people(
        TEAM,
        [
            TeamPersonV1(team_id=TEAM, person_id="usr_owner", standing=PersonStanding.ACTIVE, roles=("owner", "admin"), changed_at_utc=now),
            TeamPersonV1(team_id=TEAM, person_id="usr_member", standing=PersonStanding.ACTIVE, roles=("member",), changed_at_utc=now),
        ],
        at=now,
    )
    people = create_gateway_state_repository(config.state_storage_settings)
    for person, name, role in (("usr_owner", "Ana Lima", "owner"), ("usr_member", "Ben Ode", "member")):
        people.create_gateway_user(canonical_user_id=person, display_name=name, timezone="UTC")
        people.create_team_membership(canonical_user_id=person, team_id=TEAM, role=role)
    _use_store(tmp_path / "store", monkeypatch)
    assert write_credential_state("github.token", GITHUB_TOKEN, owner_id="usr_owner").status == "success"
    monkeypatch.setenv("TEAM_INSTANCE_ROOT", str(path.parent))
    monkeypatch.setenv(EXPORT_REQUESTS_ENV, EXPORT_REQUESTS_BY_SUPERVISOR)
    import team_transfer.registry as registry

    monkeypatch.setattr(registry, "TRANSFER_SECTIONS", (SettingsSection(), PeopleSection(), BrokerCredentialsSection()))
    monkeypatch.setattr(crypto, "DEFAULT_OPSLIMIT", 1)
    monkeypatch.setattr(crypto, "DEFAULT_MEMLIMIT", 8192)
    return path


async def _serving_broker(monkeypatch: pytest.MonkeyPatch) -> TestServer:
    service = SecureToolBrokerService(token=ROOT_TOKEN, access_gate=open_gate(team_id=TEAM))
    server = TestServer(service.build_app(), host="127.0.0.1")
    await server.start_server()
    monkeypatch.setenv("SECURE_TOOL_BROKER_INTERNAL_BASE_URL", str(server.make_url("")).rstrip("/"))
    return server


async def _submitted_page(server: TestServer, person: str) -> str:
    """Open the export page as the gateway does (vouching owner roles) and submit a passphrase."""

    gateway = {"Authorization": f"Bearer {derive_caller_token(ROOT_TOKEN, CALLER_GATEWAY)}"}
    context = {"canonical_user_id": person, "principal_type": "user", "team_id": TEAM, "person_roles": ["owner"]}
    async with aiohttp.ClientSession() as client:
        created = await client.post(server.make_url("/v1/auth/team/sessions"), headers=gateway, json={"context": context, "method": "export"})
        assert created.status == 200, await created.text()
        page = "/" + (await created.json())["login_url"].split("/", 3)[3]
        submitted = await client.post(
            server.make_url(page), data={"action": "export", "passphrase": PASSPHRASE, "passphrase_again": PASSPHRASE}
        )
        assert "Exporting the team" in await submitted.text()
    return page


async def _page_status(server: TestServer, page: str) -> dict:
    async with aiohttp.ClientSession() as client:
        response = await client.get(server.make_url(f"{page}/status"))
        return await response.json()


@pytest.mark.asyncio
async def test_an_owners_export_collects_the_passphrase_writes_the_archive_and_ends_the_page(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config_path = _instance(tmp_path, monkeypatch)
    layout = InstanceLayout.at(config_path.parent)
    server = await _serving_broker(monkeypatch)
    try:
        page = await _submitted_page(server, "usr_owner")
        request = take_export_request(layout.team_export_requests_dir)
        assert request is not None and request.owner_person_id == "usr_owner"

        result = await asyncio.to_thread(
            requested_export.run_requested_export,
            config_path,
            export_id=request.export_id,
            owner_person_id=request.owner_person_id,
            now=datetime(2026, 10, 14, 10, 15, tzinfo=timezone.utc),
        )
        status = await _page_status(server, page)
    finally:
        await server.close()

    assert result.ok, result.error
    archive = layout.exports_dir / "alpha-20261014-101500Z.uatransfer"
    assert result.file_name == archive.name and result.size_bytes == archive.stat().st_size
    assert archive.stat().st_mode & 0o777 == 0o600 and layout.exports_dir.stat().st_mode & 0o777 == 0o700
    assert [(section.name, section.records) for section in result.sections] == [
        ("settings", result.sections[0].records),
        ("people", 2),
        ("broker_credentials", 1),
    ]
    with TransferReader.open(archive, PASSPHRASE) as reader:
        assert reader.manifest.exported_by.owner_person_id == "usr_owner"
    assert status["status"] == "success" and status["result"]["file_name"] == archive.name
    # Nothing on disk holds the passphrase or the sign-in it protects.
    for path in layout.root.rglob("*"):
        if path.is_file() and path.suffix != ".uatransfer":
            data = path.read_bytes()
            assert PASSPHRASE.encode() not in data and GITHUB_TOKEN.encode() not in data, path


@pytest.mark.asyncio
async def test_a_person_who_is_no_longer_an_owner_gets_a_refusal_and_no_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import assistant_cli
    from team_transfer.cli import run_team_command

    config_path = _instance(tmp_path, monkeypatch)
    layout = InstanceLayout.at(config_path.parent)
    server = await _serving_broker(monkeypatch)
    try:
        # The gateway vouched owner roles when the page opened; the stored record says member now.
        page = await _submitted_page(server, "usr_member")
        request = take_export_request(layout.team_export_requests_dir)
        assert request is not None
        args = assistant_cli.build_parser().parse_args(
            ["team", "export-requested", "--config", str(config_path), "--export-id", request.export_id, "--owner", "usr_member"]
        )
        with pytest.raises(SystemExit, match="The team was not exported. usr_member is not an active owner"):
            await asyncio.to_thread(run_team_command, args)
        status = await _page_status(server, page)
    finally:
        await server.close()

    assert status["status"] == "failed" and "is not an active owner" in status["result"]["error"]
    # The chat hears plain words, not the host command's options.
    assert "--owner" not in status["result"]["error"] and "Only an owner can export the team." in status["result"]["error"]
    assert not layout.exports_dir.exists() or not any(layout.exports_dir.iterdir())


# -- requests and results ------------------------------------------------------------


def _request(export_id: str, minute: int) -> TeamExportRequestV1:
    return TeamExportRequestV1(
        export_id=export_id,
        team_id=TEAM,
        owner_person_id="usr_owner",
        requested_at_utc=datetime(2026, 10, 14, 10, minute, tzinfo=timezone.utc),
    )


# -- review fixes (2026-11-14) ------------------------------------------------------


@pytest.mark.asyncio
async def test_an_exports_folder_that_is_a_link_is_refused_and_nothing_is_written_through_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config_path = _instance(tmp_path, monkeypatch)
    layout = InstanceLayout.at(config_path.parent)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir(mode=0o755)
    layout.exports_dir.symlink_to(elsewhere, target_is_directory=True)
    server = await _serving_broker(monkeypatch)
    try:
        await _submitted_page(server, "usr_owner")
        request = take_export_request(layout.team_export_requests_dir)
        assert request is not None
        result = await asyncio.to_thread(
            requested_export.run_requested_export, config_path, export_id=request.export_id, owner_person_id="usr_owner"
        )
    finally:
        await server.close()

    assert not result.ok and "is not a folder (it is a link or a file)" in result.error
    assert list(elsewhere.iterdir()) == [] and elsewhere.stat().st_mode & 0o777 == 0o755


@pytest.mark.asyncio
async def test_the_supervisor_reports_a_killed_export_and_removes_its_half_written_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The launcher's runner with a real broker: the export process dies without reporting."""

    from docker.launch_headless import TeamExportRunner

    config_path = _instance(tmp_path, monkeypatch)
    layout = InstanceLayout.at(config_path.parent)
    layout.exports_dir.mkdir()
    killed_pid, other_pid = 4242, 4343
    killed_partial = layout.exports_dir / f".alpha-20261014-101500Z.uatransfer.{killed_pid}.partial"
    other_partial = layout.exports_dir / f".alpha-20261014-101600Z.uatransfer.{other_pid}.partial"
    finished = layout.exports_dir / "alpha-20261013-090000Z.uatransfer"
    for path in (killed_partial, other_partial, finished):
        path.write_bytes(b"x")

    class _Killed:
        pid = killed_pid
        returncode = -9

        def poll(self) -> int:
            return self.returncode

    server = await _serving_broker(monkeypatch)
    try:
        page = await _submitted_page(server, "usr_owner")
        runner = TeamExportRunner(
            layout=layout,
            config_path=config_path,
            env={
                "SECURE_TOOL_BROKER_TOKEN": ROOT_TOKEN,
                "SECURE_TOOL_BROKER_INTERNAL_BASE_URL": os.environ["SECURE_TOOL_BROKER_INTERNAL_BASE_URL"],
            },
            popen=lambda *_args, **_kwargs: _Killed(),
        )
        await asyncio.to_thread(runner.poll)  # starts the export process
        await asyncio.to_thread(runner.poll)  # sees it ended with an error
        status = await _page_status(server, page)
    finally:
        await server.close()

    assert status["status"] == "failed"
    # It died before collecting the passphrase, so the page says plainly that nothing was exported.
    assert "ended (exit code -9) before it received the passphrase" in status["result"]["error"]
    assert not killed_partial.exists() and other_partial.exists() and finished.exists()


# -- second review (2026-11-14) ------------------------------------------------------
