"""``/upgrade``'s export, end to end with a real broker: page, request, export process, result.

The broker is the real app on a loopback port (file credential backend), with
one stored sign-in. The owner's page is opened as the gateway opens it and
submitted as the browser does; the export process
(``team_transfer.requested_export``) then collects the passphrase over HTTP as
the operator, writes the archive into ``exports/`` and reports the result,
which the page and its status route show. Also covered: a person who is no
longer an owner when the export runs gets a refusal on the page and no file;
the file is given to the data folder's owner when the export runs as root; an
instance on an external NATS server gets the export's ``NATS:`` line on the
result, the page, the chat message and in the log (also when the archive's
parts could not be read afterwards), and notices past the result's bound stay
in the log; and the request and result helpers (``ua_kernel.transfer.export_requests``).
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
from custom_messages.contracts.access_v2 import PersonStanding, TeamPersonV1, new_person_ref
from ua_kernel.instance_layout import InstanceLayout
from secure_tool_broker.service import SecureToolBrokerService
from storage.access_repository import AccessRepository
from storage.gateway_state_repository import create_gateway_state_repository
from team_transfer import requested_export
from ua_kernel.transfer import crypto
from team_transfer.broker_credentials import BrokerCredentialsSection
from ua_kernel.transfer.container import TransferReader
from ua_kernel.transfer.export_requests import (
    EXPORT_REQUESTS_BY_SUPERVISOR,
    EXPORT_REQUESTS_ENV,
    TeamExportRequestV1,
    TeamExportResultV1,
    take_export_request,
)
from team_transfer.people import PeopleSection
from team_transfer.sections import RecordOutcome
from team_transfer.service import import_team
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
            TeamPersonV1(person_ref=new_person_ref(), team_id=TEAM, person_id="usr_owner", standing=PersonStanding.ACTIVE, roles=("owner", "admin"), changed_at_utc=now),
            TeamPersonV1(person_ref=new_person_ref(), team_id=TEAM, person_id="usr_member", standing=PersonStanding.ACTIVE, roles=("member",), changed_at_utc=now),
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

    # Round trip: the archive /upgrade wrote imports into a fresh instance of this version.
    # (Its stored sign-in goes through the running broker; tests/test_team_transfer_broker_credentials.py.)
    from runtime_settings.instance_config import GatewayInstanceConfig

    target = tmp_path / "fresh"
    with TransferReader.open(archive, PASSPHRASE) as reader:
        plan = import_team(reader, target, dry_run=False, sections=(SettingsSection(), PeopleSection()))
    assert plan.by_outcome(RecordOutcome.REFUSED) == []
    imported = create_gateway_state_repository(
        GatewayInstanceConfig.load(target / "instance_config.yaml").state_storage_settings
    )
    assert [(m.team_id, m.role, m.status) for m in imported.list_team_memberships("usr_owner")] == [(TEAM, "owner", "active")]
    assert imported.get_gateway_user("usr_member").display_name == "Ben Ode"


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


# --- The export's notices (an external NATS server) -----------------------------------------------

EXTERNAL_NATS = "tls://nats.example.invalid:4222"
NATS_PASSWORD_VALUE = "external-nats-password-value"


def _export_with_external_nats(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The running team of ``_instance``, sending its messages through an external NATS server with a login."""

    from runtime_settings.instance_secrets import NATS_DECISION_ENV_NAMES
    from ua_kernel.removed_env_vars import REMOVED_NATS_AUTH_ENV_VARS
    import team_transfer.registry as registry
    from team_transfer.operator_secrets import OperatorSecretsSection

    config_path = _instance(tmp_path, monkeypatch)
    # The shell running the tests may set any of these (tests/test_team_transfer_operator_secrets.py).
    for name in (*NATS_DECISION_ENV_NAMES, *REMOVED_NATS_AUTH_ENV_VARS, "TEAM_LOCAL_NATS_ENABLED"):
        for form in (name, f"{name}_FILE"):
            monkeypatch.delenv(form, raising=False)
    team_env = config_path.parent / "team.env"
    team_env.write_text(
        team_env.read_text() + f"NATS_URL={EXTERNAL_NATS}\nNATS_USER=nats-user\nNATS_PASSWORD={NATS_PASSWORD_VALUE}\n"
    )
    monkeypatch.setattr(registry, "TRANSFER_SECTIONS", (*registry.TRANSFER_SECTIONS, OperatorSecretsSection()))
    return config_path


def _cannot_describe(_manifest):
    raise RuntimeError("cannot describe")


COMPOSE_NATS = "tls://compose.example.invalid:4222"


@pytest.mark.asyncio
@pytest.mark.parametrize("report_incomplete", [False, True], ids=["described", "report_incomplete"])
@pytest.mark.parametrize("compose_address", [False, True], ids=["team_env_address", "compose_address"])
async def test_upgrade_tells_the_owner_what_an_external_nats_server_needs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    report_incomplete: bool,
    compose_address: bool,
) -> None:
    """F3 (GEN-1): the NATS lines ``team export`` prints reach /upgrade's result, page and chat message, and the log.

    Without them an owner moving a team on an external NATS server starts the new instance with its own
    server, cutting off remote workers. A result whose parts could not be read afterwards keeps them too.
    With ``compose_address`` the instance's container sets another NATS_URL than team.env (the supervisor
    starts the export with that environment), so the first line comes too, worded for /upgrade (C14).
    """

    from assistant_gateway.application.broker_session_watch import WATCH_FINISHED, BrokerSessionOutcome
    from assistant_gateway.application.team_exports import team_export_result_text
    from secure_tool_broker import team_export_page
    from ua_kernel.transfer.export_requests import NOTICES_HEADING

    config_path = _export_with_external_nats(tmp_path, monkeypatch)
    if compose_address:
        monkeypatch.setenv("NATS_URL", COMPOSE_NATS)
    layout = InstanceLayout.at(config_path.parent)
    if report_incomplete:
        monkeypatch.setattr(requested_export, "export_sections", _cannot_describe)
    server = await _serving_broker(monkeypatch)
    try:
        page = await _submitted_page(server, "usr_owner")
        request = take_export_request(layout.team_export_requests_dir)
        assert request is not None
        with caplog.at_level("INFO", logger=requested_export.__name__):
            result = await asyncio.to_thread(
                requested_export.run_requested_export, config_path, export_id=request.export_id, owner_person_id="usr_owner"
            )
        status = await _page_status(server, page)
        async with aiohttp.ClientSession() as client:
            shown = await (await client.get(server.make_url(page))).text()
    finally:
        await server.close()

    assert result.ok and (result.note == requested_export.REPORT_INCOMPLETE_NOTE) is report_incomplete
    *unused, notice = result.notices
    assert notice.startswith("NATS: the server is external (operator mode).")
    assert "assistant_cli nats external-account-setup" in notice
    assert "do not travel: TEAM_LOCAL_NATS_ENABLED=false, NATS_URL." in notice
    if compose_address:
        # The line reads right where the owner sees it: the export ran in the instance's own environment.
        (first,) = unused
        assert first.startswith(
            "NATS: with the environment this export ran in (the instance's own, under /upgrade) laid over team.env, "
            "the instance would use NATS_URL, which this export did not use."
        )
        assert "this command" not in first
    else:
        assert unused == []
    notices = list(result.notices)
    for each in notices:
        assert EXTERNAL_NATS not in each and COMPOSE_NATS not in each and NATS_PASSWORD_VALUE not in each, "names only"
    assert status["status"] == "success" and status["result"]["notices"] == notices
    listed = "".join(f"<li>{team_export_page._e(each)}</li>" for each in notices)
    assert f"<h2>{NOTICES_HEADING}</h2><ul>{listed}</ul><h2>Next steps</h2>" in shown
    chat = team_export_result_text(BrokerSessionOutcome(WATCH_FINISHED, status))
    bullets = "".join(f"\n- {each}" for each in notices)
    assert f"\n\n{NOTICES_HEADING}:{bullets}\n\nNext steps:\n1. " in chat
    logged = [record.getMessage() for record in caplog.records if "event=team_export_notice " in record.getMessage()]
    assert logged == [f"Team export notice. event=team_export_notice export_id={request.export_id} notice={each}" for each in notices]


def test_notices_past_the_results_bound_stay_in_the_log(caplog: pytest.LogCaptureFixture) -> None:
    """A published archive's result must always validate, so notices beyond the bound are logged, not dropped silently."""

    from ua_kernel.transfer.export_requests import EXPORT_NOTICES_MAX

    many = [f"Notice {number}." for number in range(EXPORT_NOTICES_MAX + 2)]

    with caplog.at_level("INFO", logger=requested_export.__name__):
        kept = requested_export._result_notices([*many, "", "  "], "exp_aaaaaaaaaaaaaaaaaaaaaa")

    assert kept == tuple(many[:EXPORT_NOTICES_MAX])
    TeamExportResultV1(
        export_id="exp_aaaaaaaaaaaaaaaaaaaaaa", team_id=TEAM, owner_person_id="usr_owner", ok=True, notices=kept
    )
    assert caplog.text.count("event=team_export_notice ") == EXPORT_NOTICES_MAX + 2
    assert f"event=team_export_notices_cut export_id=exp_aaaaaaaaaaaaaaaaaaaaaa shown={EXPORT_NOTICES_MAX} " in caplog.text
    with pytest.raises(ValueError):
        TeamExportResultV1(
            export_id="exp_aaaaaaaaaaaaaaaaaaaaaa", team_id=TEAM, owner_person_id="usr_owner", ok=True, notices=tuple(many)
        )
