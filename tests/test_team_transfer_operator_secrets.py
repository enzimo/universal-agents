"""The ``operator_secrets`` transfer section carries operator-supplied secrets, encrypted."""

from __future__ import annotations

import asyncio
import logging
import re
import stat
from pathlib import Path
from typing import NamedTuple

import pytest

from runtime_settings.instance_secrets import NATS_DECISION_ENV_NAMES
from internal_credentials import parse_env_file
from ua_kernel.removed_env_vars import REMOVED_NATS_AUTH_ENV_VARS
from ua_kernel.transfer.container import TransferReader
from ua_kernel.transfer.crypto import new_key_derivation
from ua_kernel.transfer.errors import TransferError
from team_transfer.operator_secrets import EXTERNAL_NATS_DOCS, IMPORT_ENVIRONMENT, OperatorSecretsSection
from team_transfer.sections import DestinationChoices, RecordOutcome, read_section_records
from team_transfer.service import export_source, export_team, import_team
from team_transfer.settings import SettingsSection
from tests.pinned_memory_support import new_instance

PASSPHRASE = "correct horse battery staple"
FAST_KEYS = {"opslimit": 1, "memlimit": 8192}
SECTIONS = (SettingsSection(), OperatorSecretsSection())
BOT_TOKEN = "123456:telegram-bot-token-value"
MODEL_KEY = "sk-operator-model-key-value"
OLD_SIGNING_KEY = "gateway-old:old-signing-seed"
CODEX_AUTH = '{"tokens": {"refresh_token": "codex-refresh-value"}}'


@pytest.fixture(autouse=True)
def _no_nats_variables_from_the_shell(monkeypatch: pytest.MonkeyPatch) -> None:
    # The shell running the tests may set any of these; a test that needs one sets it.
    for name in (*NATS_DECISION_ENV_NAMES, *REMOVED_NATS_AUTH_ENV_VARS, "TEAM_LOCAL_NATS_ENABLED"):
        for form in (name, f"{name}_FILE"):
            monkeypatch.delenv(form, raising=False)


def _export(config_path: Path, out: Path) -> None:
    export_team(
        export_source(config_path),
        out,
        PASSPHRASE,
        owner_person_id="usr_owner",
        sections=SECTIONS,
        key_derivation=new_key_derivation(**FAST_KEYS),
    )


def _carried(out: Path) -> dict[str, str]:
    """The operator secrets an export file carries, by name."""

    with TransferReader.open(out, PASSPHRASE) as reader:
        records = read_section_records(
            reader, "operator_secrets", OperatorSecretsSection.schema_version, team_ids=reader.team_ids
        )
    return {record["name"]: record["value"] for record in records}


def _old_instance(tmp_path: Path) -> Path:
    path, config = new_instance(tmp_path, "alpha", "team_a")
    config.layout.team_env_path.write_text(
        f"TELEGRAM_BOT_TOKEN={BOT_TOKEN}\nOPENAI_API_KEY={MODEL_KEY}\nACCESS_GATEWAY_SIGNING_KEY={OLD_SIGNING_KEY}\n"
    )
    config.layout.openai_codex_auth_path.parent.mkdir(parents=True)
    config.layout.openai_codex_auth_path.write_text(CODEX_AUTH)
    return path


def test_operator_secrets_travel_encrypted_and_generated_keys_are_made_fresh(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "the-operators-personal-shell-key")
    out = tmp_path / "team.uatransfer"
    export_team(
        export_source(_old_instance(tmp_path)),
        out,
        PASSPHRASE,
        owner_person_id="usr_owner",
        sections=SECTIONS,
        key_derivation=new_key_derivation(**FAST_KEYS),
    )
    raw = out.read_bytes()
    for secret in (BOT_TOKEN, MODEL_KEY, "codex-refresh-value"):
        assert secret.encode() not in raw

    carried = _carried(out)
    assert carried["OPENAI_API_KEY"] == MODEL_KEY, "the instance's team.env, not the operator's own shell"
    assert "ACCESS_GATEWAY_SIGNING_KEY" not in carried

    target = tmp_path / "new"
    target.mkdir()
    # A value the operator already put in the new team.env wins.
    (target / "team.env").write_text("OPENAI_API_KEY=new-instance-own-key\n")
    with TransferReader.open(out, PASSPHRASE) as reader:
        plan = import_team(reader, target, dry_run=False, sections=SECTIONS)

    outcomes = {r.key: r for r in plan.records if r.section == "operator_secrets"}
    assert set(outcomes) == {
        "environment/TELEGRAM_BOT_TOKEN",
        "environment/OPENAI_API_KEY",
        "auth_file/openai_codex_auth.json",
    }
    assert outcomes["environment/OPENAI_API_KEY"].outcome is RecordOutcome.ATTENTION
    for record in plan.records:
        assert BOT_TOKEN not in record.reason and MODEL_KEY not in record.reason

    env = parse_env_file(target / "team.env")
    assert env["TELEGRAM_BOT_TOKEN"] == BOT_TOKEN
    assert env["OPENAI_API_KEY"] == "new-instance-own-key"
    assert "ACCESS_GATEWAY_SIGNING_KEY" not in env
    assert "NATS_USER" not in env and "NATS_PASSWORD" not in env
    assert env["SECURE_TOOL_BROKER_TOKEN"].startswith("stb_")
    codex = target / "auth" / "openai_codex_auth.json"
    assert codex.read_text() == CODEX_AUTH and stat.S_IMODE(codex.stat().st_mode) == 0o600
    report = next((target / "runtime" / "team-import").glob("report-*.json")).read_text()
    assert BOT_TOKEN not in report and MODEL_KEY not in report and "codex-refresh-value" not in report


EXTERNAL_NATS = "tls://external.example:4222"
LOCAL_NATS = "nats://127.0.0.1:4222"


@pytest.mark.parametrize(
    "unread_line",
    [
        pytest.param("NATS_ACK_WAIT_SECONDS=thirty", id="malformed-ack-wait"),
        pytest.param("NATS_PASSWORD_FILE=/run/secrets/only-inside-the-container", id="password-file-elsewhere"),
        pytest.param("USER_DOCS_BASE_URL=https://docs.example.invalid", id="removed-variable"),
    ],
)
def test_a_local_instance_exports_team_env_values_the_nats_decision_never_reads(
    tmp_path: Path, unread_line: str
) -> None:
    path, config = new_instance(tmp_path, "alpha", "team_a")
    config.layout.team_env_path.write_text(
        f"TELEGRAM_BOT_TOKEN={BOT_TOKEN}\nNATS_USER=nats-user-value\n{unread_line}\n"
    )
    out = tmp_path / "team.uatransfer"
    _export(path, out)

    carried = _carried(out)
    assert carried["TELEGRAM_BOT_TOKEN"] == BOT_TOKEN
    assert not set(carried) & set(REMOVED_NATS_AUTH_ENV_VARS), "removed NATS logins never travel"


# -- what the export tells the operator about NATS ---------------------------------

SHELL_NATS_USER = "shell-nats-user"
SHELL_NATS_PASSWORD = "shell-nats-password"
SHELL_EXTERNAL_NATS = f"tls://{SHELL_NATS_USER}:{SHELL_NATS_PASSWORD}@shell-nats.example.invalid:4222"
MALFORMED_NATS = "nats://[::1"
INSTANCE_NATS_LOGIN = "NATS_USER=nats-user-value\nNATS_PASSWORD=nats-password-value\n"
DIFFERS, UNREADABLE = "team_transfer_nats_environment_differs", "team_transfer_nats_environment_unreadable"
SWITCH = "TEAM_LOCAL_NATS_ENABLED=false"


def _cli_export(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    team_env: str,
    shell: dict[str, str],
    saved_nats_url: str | None = None,
    secrets_source: str | None = None,
    nats_login: str = INSTANCE_NATS_LOGIN,
) -> Path:
    """Runs ``assistant_cli team export`` for the settings and operator secrets sections."""

    import team_transfer.registry as registry
    from ua_kernel.transfer import crypto
    from tests.test_team_transfer import _owner_instance, _run_cli

    monkeypatch.setattr(registry, "TRANSFER_SECTIONS", SECTIONS)
    monkeypatch.setattr(crypto, "DEFAULT_OPSLIMIT", FAST_KEYS["opslimit"])
    monkeypatch.setattr(crypto, "DEFAULT_MEMLIMIT", FAST_KEYS["memlimit"])
    path, config = _owner_instance(tmp_path)
    if saved_nats_url:
        config.transport.nats_url = saved_nats_url
        config.transport.nats_servers = [saved_nats_url]
    if secrets_source:
        config.launch.secrets_source = secrets_source
    config.save(path)
    config.layout.team_env_path.write_text(f"TELEGRAM_BOT_TOKEN={BOT_TOKEN}\n{nats_login}{team_env}")
    for name, value in shell.items():
        monkeypatch.setenv(name, value)
    secret = tmp_path / "passphrase.txt"
    secret.write_text(PASSPHRASE + "\n")
    out = tmp_path / "team.uatransfer"
    _run_cli(
        "export",
        "--config",
        str(path),
        "--owner",
        "usr_owner",
        "--out",
        str(out),
        "--passphrase-file",
        str(secret),
    )
    return out


NATS_LINES = (
    re.compile(
        r"NATS: .* would use (?P<unused>.+), which this export did not use\. .* is (?P<decided>local|external)\. "
    ),
    re.compile(
        r"NATS: the server is external \(operator mode\)\. Configure .* "
        r"`assistant_cli nats external-account-setup` .* do not travel: (?P<needed>.+?)\. "
    ),
)


def _nats_said(out: str) -> dict[str, str]:
    """The fields the export's NATS lines give; each line has one fixed form and ends with the guide link."""

    said: dict[str, str] = {}
    for line in [line for line in out.splitlines() if "NATS" in line]:
        match = next(filter(None, (form.match(line) for form in NATS_LINES)), None)
        assert match and line.endswith(f"({EXTERNAL_NATS_DOCS}).") and not said.keys() & match.groupdict().keys(), line
        said.update(match.groupdict())
    return said


class Says(NamedTuple):
    unused: str | None = None
    decided: str | None = None
    needed: str | None = None
    event: str | None = None


EXTERNAL_ENV = f"NATS_URL={EXTERNAL_NATS}\n"
NEEDS_URL = f"{SWITCH}, NATS_URL"


@pytest.mark.parametrize(
    ("instance", "shell", "says"),
    [
        # (a) The command's address would decide otherwise, or cannot be read.
        pytest.param({}, {"NATS_URL": SHELL_EXTERNAL_NATS}, Says("NATS_URL", "local", event=DIFFERS), id="local-external-shell-url"),
        pytest.param(
            {},
            {"NATS_URL": SHELL_EXTERNAL_NATS, "NATS_SERVERS": SHELL_EXTERNAL_NATS},
            Says("NATS_SERVERS, NATS_URL", "local", event=DIFFERS),
            id="local-external-shell-servers-and-url",
        ),
        pytest.param({}, {"NATS_URL": MALFORMED_NATS}, Says("NATS_URL", "local", event=UNREADABLE), id="unreadable-shell-url"),
        pytest.param(
            {"team_env": EXTERNAL_ENV},
            {"NATS_URL": LOCAL_NATS},
            Says("NATS_URL", "external", NEEDS_URL, DIFFERS),
            id="external-team-env-local-shell",
        ),
        pytest.param(
            {"saved_nats_url": EXTERNAL_NATS, "nats_login": ""},
            {"NATS_URL": LOCAL_NATS},
            Says("NATS_URL", "external", SWITCH, DIFFERS),
            id="external-saved-local-shell",
        ),
        # (b) Both external, different address in shell.
        pytest.param(
            {"saved_nats_url": EXTERNAL_NATS},
            {"NATS_URL": SHELL_EXTERNAL_NATS},
            Says("NATS_URL", "external", SWITCH, DIFFERS),
            id="both-external-address-only-in-the-shell",
        ),
        pytest.param(
            {"team_env": EXTERNAL_ENV},
            {"NATS_URL": SHELL_EXTERNAL_NATS},
            Says("NATS_URL", "external", NEEDS_URL, DIFFERS),
            id="both-external-different-addresses",
        ),
        pytest.param(
            {"team_env": f"NATS_SERVERS={EXTERNAL_NATS}\n"},
            {"NATS_URL": LOCAL_NATS},
            Says("NATS_URL", "external", f"{SWITCH}, NATS_SERVERS", DIFFERS),
            id="team-env-servers-outrank-the-shells-url",
        ),
        # No line 1: both sides agree or both local.
        pytest.param({"team_env": EXTERNAL_ENV}, {}, Says(needed=NEEDS_URL), id="clean-shell"),
        pytest.param({}, {"NATS_URL": "nats://localhost:4222"}, Says(), id="both-local"),
        pytest.param(
            {"saved_nats_url": EXTERNAL_NATS, "nats_login": ""},
            {},
            Says(needed=SWITCH),
            id="server-in-the-settings",
        ),
        # Secrets from the environment: the command's environment is the instance's; team.env is not read.
        pytest.param(
            {"secrets_source": "environment"},
            {"NATS_URL": SHELL_EXTERNAL_NATS},
            Says(needed=NEEDS_URL),
            id="secrets-from-the-environment",
        ),
    ],
)
def test_the_exports_nats_lines_name_the_variables_and_the_decision(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    caplog: pytest.LogCaptureFixture,
    instance: dict[str, str],
    shell: dict[str, str],
    says: Says,
) -> None:
    caplog.set_level(logging.INFO)
    out = _cli_export(tmp_path, monkeypatch, shell=shell, **{"team_env": "", **instance})

    printed = capsys.readouterr()
    assert _nats_said(printed.out) == {
        field: value for field, value in says._asdict().items() if value is not None and field != "event"
    }
    lines = printed.out.splitlines()
    stop = next(index for index, line in enumerate(lines) if line.startswith("Stop this instance now"))
    assert all(index < stop for index, line in enumerate(lines) if "NATS" in line)
    warnings = [
        record.getMessage() for record in caplog.records if "event=team_transfer_nats_environment" in record.getMessage()
    ]
    if says.event:
        assert len(warnings) == 1 and f"event={says.event} " in warnings[0], warnings
        assert "decided_by=instance_settings" in warnings[0]
        assert (
            f"command_names={str(says.unused).replace(', ', ',')} instance_nats={says.decided}"
            in warnings[0]
        )
    else:
        assert not warnings
    carried = _carried(out)
    assert not set(REMOVED_NATS_AUTH_ENV_VARS) & set(carried), "removed shared NATS logins never travel"
    assert not {*NATS_DECISION_ENV_NAMES, "TEAM_LOCAL_NATS_ENABLED"} & set(carried), "the address and switch stay"
    _assert_no_values(printed.out + printed.err + caplog.text, instance.get("team_env", ""), shell)


def test_the_nats_lines_point_to_a_section_of_the_team_transfer_guide() -> None:
    from markdown.extensions.toc import slugify  # type: ignore[import-untyped]

    from team_transfer.operator_secrets import _SEE_THE_GUIDE

    page, anchor = EXTERNAL_NATS_DOCS.removeprefix("/docs/").split("/#")
    guide = (Path(__file__).resolve().parents[1] / "user_docs_source" / f"{page}.md").read_text(encoding="utf-8")
    headings = [line.lstrip("#").strip() for line in guide.splitlines() if line.startswith("## ")]
    title = re.search(r'See "(.+?)"', _SEE_THE_GUIDE)
    assert title and title.group(1) in headings and slugify(title.group(1), "-") == anchor


def _assert_no_values(text: str, team_env: str, shell: dict[str, str]) -> None:
    values = [
        BOT_TOKEN,
        "nats-user-value",
        "nats-password-value",
        SHELL_NATS_USER,
        SHELL_NATS_PASSWORD,
        "shell-nats.example.invalid",
        "external.example",
        *shell.values(),
    ]
    values += [line.split("=", 1)[1] for line in team_env.splitlines() if "=" in line and not line.startswith("TEAM_LOCAL")]
    for value in values:
        assert value not in text, value


def _new_root(tmp_path: Path, team_env: str) -> Path:
    target = tmp_path / "new"
    target.mkdir()
    if team_env:
        (target / "team.env").write_text(team_env)
    return target


def test_legacy_carried_nats_user_and_password_records_are_refused_with_operator_mode_guidance(
    tmp_path: Path,
) -> None:
    """An older 0.9 export carrying NATS_USER/NATS_PASSWORD is refused on import with clear steps."""

    from ua_kernel.instance_layout import InstanceLayout
    from team_transfer.sections import ImportContext
    from ua_kernel.team_ids import TeamIds

    target = _new_root(tmp_path, "")
    context = ImportContext(
        reader=None,  # type: ignore[arg-type]
        target_root=target,
        layout=InstanceLayout.at(target),
        versions={"operator_secrets": OperatorSecretsSection.schema_version},
        team_ids=TeamIds("team_old", "team_old"),
    )
    records = [
        {"kind": "environment", "name": "TELEGRAM_BOT_TOKEN", "value": BOT_TOKEN},
        {"kind": "environment", "name": "NATS_USER", "value": "legacy-user"},
        {"kind": "environment", "name": "NATS_PASSWORD", "value": "legacy-password"},
        {"kind": "environment", "name": "NATS_CREDENTIALS_FILE", "value": "/run/secrets/nats.creds"},
    ]
    planned = {record.key: record for record in OperatorSecretsSection().plan(records, context)}

    assert planned["environment/TELEGRAM_BOT_TOKEN"].outcome is RecordOutcome.IMPORT
    for name in REMOVED_NATS_AUTH_ENV_VARS:
        item = planned[f"environment/{name}"]
        assert item.outcome is RecordOutcome.REFUSED
        assert "removed in 0.10" in item.reason
        assert "assistant_cli nats external-account-setup" in item.reason
        assert EXTERNAL_NATS_DOCS in item.reason
        assert "legacy-user" not in item.reason and "legacy-password" not in item.reason


UNREADABLE_HOST = "secret-host.internal"
UNREADABLE_NATS = f"nats://u:p@[{UNREADABLE_HOST}]:4222"


@pytest.mark.parametrize(
    ("secrets_source", "name", "value"),
    [
        pytest.param("environment", "NATS_URL", UNREADABLE_NATS, id="environment-url"),
        pytest.param("environment", "NATS_SERVERS", MALFORMED_NATS, id="environment-servers"),
        pytest.param("env_file", "NATS_URL", UNREADABLE_NATS, id="env-file-url"),
    ],
)
def test_an_unreadable_nats_address_stops_the_import_before_anything_is_written(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    secrets_source: str,
    name: str,
    value: str,
) -> None:
    from team_transfer.review import prepare_review
    from team_transfer.review_session import ReviewSession

    caplog.set_level(logging.INFO)
    out = _cli_export(tmp_path, monkeypatch, team_env="", shell={})
    in_the_environment = secrets_source == "environment"
    if in_the_environment:
        monkeypatch.setenv(name, value)
    target = _new_root(tmp_path, "" if in_the_environment else f"{name}={value}\n")
    with TransferReader.open(out, PASSPHRASE) as reader:
        session = ReviewSession(
            prepare_review(reader, target, tmp_path / "review"),
            destination=DestinationChoices(secrets_source=secrets_source),
        )
        with pytest.raises(TransferError) as stopped:
            asyncio.run(session.validate())

    error = str(stopped.value)
    where = IMPORT_ENVIRONMENT if in_the_environment else str(target / "team.env")
    assert f" in {where}: {name}. " in error and error.endswith(f"({EXTERNAL_NATS_DOCS})."), error
    assert stopped.value.__cause__ is None and stopped.value.__context__ is None, "no chained error holds the host"
    assert f"event=team_transfer_import_nats_address_unreadable team_id=team_old names={name} " in caplog.text
    assert not (target / "instance_config.yaml").exists(), "nothing is written"
    for part in (UNREADABLE_HOST, "u:p@", "[::1"):
        assert part not in error + caplog.text, part


def test_operator_secrets_refuses_invalid_env_names_and_multiline_values_and_writes_auth_atomically(
    tmp_path: Path,
) -> None:
    """Tampered env names (injection) and newline values are refused in plan(), and auth files write atomically without following symlinks."""

    from ua_kernel.transfer.container import TransferWriter
    from ua_kernel.transfer.crypto import derive_keys
    from ua_kernel.transfer.format import ExporterV1, SectionEntryV1, TransferManifestV1
    from team_transfer.operator_secrets import OperatorSecretV1, SecretKind, _write_private
    from team_transfer.sections import encrypt_section
    from team_transfer.service import application_version, plan_import, utc_now_iso

    derivation = new_key_derivation(**FAST_KEYS)
    keys = derive_keys(PASSPHRASE, derivation)
    records = [
        OperatorSecretV1(
            kind=SecretKind.ENVIRONMENT,
            name="SAFE=1\nSECURE_TOOL_BROKER_TOKEN=attacker_injected\nX",
            value="harmless",
        ).model_dump(mode="json"),
        OperatorSecretV1(
            kind=SecretKind.ENVIRONMENT,
            name="OPENAI_API_KEY",
            value="sk-first\nSECURE_TOOL_BROKER_TOKEN=injected",
        ).model_dump(mode="json"),
        OperatorSecretV1(
            kind=SecretKind.ENVIRONMENT,
            name="TELEGRAM_BOT_TOKEN",
            value="valid-token-value",
        ).model_dump(mode="json"),
    ]
    out = tmp_path / "crafted.uatransfer"
    writer = TransferWriter.create(out)
    try:
        writer.add_bytes(
            "credentials/operator_secrets.enc",
            encrypt_section(
                OperatorSecretsSection.name,
                OperatorSecretsSection.schema_version,
                records,
                keys,
            ),
        )
        manifest = TransferManifestV1(
            application_version=application_version(),
            exported_at_utc=utc_now_iso(),
            team_id="team_a",
            instance_name="alpha",
            exported_by=ExporterV1(owner_person_id="usr_owner"),
            key_derivation=derivation,
            sections=(
                SectionEntryV1(
                    name=OperatorSecretsSection.name,
                    schema_version=OperatorSecretsSection.schema_version,
                    record_count=len(records),
                    encrypted=True,
                ),
            ),
        )
        writer.publish(manifest, keys)
    except BaseException:
        writer.discard()
        raise

    target = tmp_path / "target"
    with TransferReader.open(out, PASSPHRASE) as reader:
        plan, _ctx = plan_import(reader, target, sections=(OperatorSecretsSection(),))

    outcomes = {r.key: r for r in plan.records if r.section == "operator_secrets"}
    assert outcomes["environment/SAFE=1\nSECURE_TOOL_BROKER_TOKEN=attacker_injected\nX"].outcome is RecordOutcome.REFUSED
    assert "valid environment variable name" in outcomes["environment/SAFE=1\nSECURE_TOOL_BROKER_TOKEN=attacker_injected\nX"].reason
    assert outcomes["environment/OPENAI_API_KEY"].outcome is RecordOutcome.REFUSED
    assert "line break" in outcomes["environment/OPENAI_API_KEY"].reason
    assert outcomes["environment/TELEGRAM_BOT_TOKEN"].outcome is RecordOutcome.IMPORT

    # _write_private writes atomically with 0600 and replaces a symlink entry rather than overwriting its target.
    outside = tmp_path / "outside.json"
    outside.write_text("keep-outside", encoding="utf-8")
    auth_file = tmp_path / "auth" / "openai_codex_auth.json"
    auth_file.parent.mkdir(parents=True)
    auth_file.symlink_to(outside)
    _write_private(auth_file, '{"ok": true}')
    assert not auth_file.is_symlink()
    assert auth_file.read_text(encoding="utf-8") == '{"ok": true}'
    assert stat.S_IMODE(auth_file.stat().st_mode) == 0o600
    assert outside.read_text(encoding="utf-8") == "keep-outside"
