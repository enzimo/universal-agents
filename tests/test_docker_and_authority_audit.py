"""Regression tests for defects found in an audit of ``docker/``, ``installation_authority/`` and ``instance_upgrades/``.

Each section names the defect it guards:

1. The bundled PostgreSQL accepted every login without a password ("trust"), over loopback
   TCP and its local socket, so any command an agent ran could log in as the administrator.
2. An administrator's ``hosts.retire`` naming the installation authority's own host made the
   authority revoke its own certificate and NATS key.
3. A revocation whose write to ``UA1_CERTS`` failed was not written again for up to six hours.
4. The OpenShell handshake secret file was created readable by other users, and an empty
   file was handed on as the secret.
5. Ctrl+C while Sealbox or the OpenShell gateway started left the local NATS server running.
6. A legacy-SSE MCP archive that failed part-way never told administrators about the
   records it had already moved.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import hmac
import json
import logging
import os
import shutil
import socket
import stat
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Mapping
from unittest.mock import AsyncMock

import pytest
from nats.js.errors import KeyNotFoundError
from pydantic import MISSING

import docker.launch_headless as lh
import docker.run_bundle as rb
from custom_messages.contracts.access_v2 import AccessNoticeKind
from custom_transport.protocol1 import host_keys
from custom_transport.protocol1.bootstrap import BootstrapBundle, write_bundle
from custom_transport.protocol1.nats_jwt import NatsSigningKey
from custom_transport.protocol1.trust_state import PersistentTrustStore
from docker import message_hosts
from installation_authority.service import AUTHORITY_RUNTIME, CertificateRequest, InstallationAuthority
from instance_upgrades import mcp_legacy_sse_cleanup
from instance_upgrades.mcp_legacy_sse_cleanup import (
    PENDING_NOTICE_FILENAME,
    RETIRED_LEGACY_SSE_DIRNAME,
    retire_legacy_sse_mcp_records_for_launch,
)
from mcp_control.registry import resolve_mcp_connection_paths
from runtime_settings.instance_config import GatewayInstanceConfig
from storage.access_repository import AccessRepository
from tests.queue_limits_support import TEST_QUEUE_LIMITS
from ua_kernel.instance_layout import InstanceLayout
from ua_kernel.person_roles import PERSON_ROLE_ADMIN

# -- 1. the bundled PostgreSQL asks every login for a password --------------------------------------

PASSWORD_FREE_LOGIN_METHODS = {"trust", "peer", "ident", "password", "md5"}


def _target(username: str = "team", password: str | None = "team-secret", database: str = "team_agents") -> Any:
    credentials = username if password is None else f"{username}:{password}"
    return rb.BundlePostgresTarget(
        dsn=f"postgresql://{credentials}@127.0.0.1:5432/{database}",
        database_name=database,
        username=username,
        password=password,
    )


def _prepare_data_folder_steps(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[list[list[str]], list[str]]:
    """Run ``initialize_postgres_data_dir`` without PostgreSQL: the commands it runs and the steps it takes."""

    commands: list[list[str]] = []
    steps: list[str] = []
    monkeypatch.setenv("TEAM_BUNDLE_SERVICE_ROOT", str(tmp_path / "services"))
    monkeypatch.setattr(rb, "_ensure_tree_owner", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(rb, "_resolve_postgres_binary", lambda name: f"/usr/bin/{name}")
    monkeypatch.setattr(rb, "_run_checked_as_user", lambda _user, command, **_kwargs: commands.append(list(command)))
    monkeypatch.setattr(
        rb, "write_postgres_login_rules",
        lambda _data, *, new_database=False: steps.append(f"login rules (new database: {new_database})"),
        raising=False,
    )
    monkeypatch.setattr(rb, "set_postgres_admin_password", lambda _data: steps.append("admin password"), raising=False)
    return commands, steps


def test_a_new_bundled_database_is_never_created_with_password_free_logins(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    commands, steps = _prepare_data_folder_steps(tmp_path, monkeypatch)

    rb.initialize_postgres_data_dir()

    (initdb,) = commands
    assert initdb[0] == "/usr/bin/initdb"
    assert not PASSWORD_FREE_LOGIN_METHODS & set(initdb)
    # No login at all until the bundle's own rules are written, which is the next step.
    assert initdb[initdb.index("--auth-local") + 1] == "reject"
    assert initdb[initdb.index("--auth-host") + 1] == "reject"
    assert steps == ["admin password", "login rules (new database: True)"]


def test_a_database_an_earlier_release_created_gets_the_password_rules_on_every_start(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    commands, steps = _prepare_data_folder_steps(tmp_path, monkeypatch)
    data = tmp_path / "services" / "postgres" / "data"
    data.mkdir(parents=True)
    (data / "PG_VERSION").write_text("18\n", encoding="utf-8")

    rb.initialize_postgres_data_dir()

    assert commands == [], "an existing database is not created again"
    # The password first: PostgreSQL refuses that step for a data folder it cannot open (an
    # older major version's), and the rules that version's migration still needs are then kept.
    assert steps == ["admin password", "login rules (new database: False)"]


def test_every_login_rule_asks_for_a_password_over_tcp_and_the_local_socket() -> None:
    rules = [line.split() for line in rb.POSTGRES_LOGIN_RULES.splitlines() if line and not line.startswith("#")]

    assert rules, "an empty rules file would refuse every login, the runtime's too"
    assert {rule[-1] for rule in rules} == {"scram-sha-256"}
    for database in ("all", "replication"):
        covered = {(rule[0], rule[3] if rule[0] == "host" else "") for rule in rules if rule[1] == database}
        assert covered == {("local", ""), ("host", "127.0.0.1/32"), ("host", "::1/128")}
    assert all(rule[2] == "all" for rule in rules), "no user is left out of the password rule"


def test_login_rules_replace_the_password_free_ones_of_an_earlier_release(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    owners: list[tuple[Path, str, str]] = []
    monkeypatch.setattr(
        rb.shutil, "chown", lambda path, user=None, group=None: owners.append((Path(path), user, group))
    )
    rules_path = tmp_path / "pg_hba.conf"
    rules_path.write_text("local all all trust\nhost all all 127.0.0.1/32 trust\n", encoding="utf-8")
    rules_path.chmod(0o644)

    with caplog.at_level(logging.WARNING):
        rb.write_postgres_login_rules(tmp_path)

    assert rules_path.read_text(encoding="utf-8") == rb.POSTGRES_LOGIN_RULES
    assert "trust" not in rules_path.read_text(encoding="utf-8").replace("# Written", "")
    assert stat.S_IMODE(rules_path.stat().st_mode) == 0o600
    assert owners == [(rules_path, "postgres", "postgres")]
    assert "event=bundled_postgres_login_rules_replaced" in caplog.text and "password_free_before=true" in caplog.text
    assert [path.name for path in tmp_path.iterdir()] == ["pg_hba.conf"], "no temporary file is left"

    caplog.clear()
    with caplog.at_level(logging.WARNING):
        rb.write_postgres_login_rules(tmp_path)
    assert "bundled_postgres_login_rules_replaced" not in caplog.text, "unchanged rules are not reported again"

    # A new database only had the rules it was created with, which let nobody in: nothing to report.
    rules_path.write_text("local all all reject\n", encoding="utf-8")
    rb.write_postgres_login_rules(tmp_path, new_database=True)
    assert rules_path.read_text(encoding="utf-8") == rb.POSTGRES_LOGIN_RULES
    assert "bundled_postgres_login_rules_replaced" not in caplog.text


def _single_user_reply(*, answered: bool) -> subprocess.CompletedProcess[str]:
    """What PostgreSQL's single-user mode prints: the check's answer on stdout, a failed statement on stderr."""

    answer = "".join(rb.POSTGRES_ADMIN_PASSWORD_SET_PARTS)
    stdout = f'backend> backend> \t 1: outcome = "{answer}"\t(typeid = 25, len = -1)\n' if answered else "backend> "
    return subprocess.CompletedProcess(args=[], returncode=0, stdout=stdout, stderr="")


def test_the_administrator_password_is_set_without_a_login_and_never_on_a_command_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[dict[str, Any]] = []

    def run_as_user(user: str, command: Any, **options: Any) -> subprocess.CompletedProcess[str]:
        calls.append({"user": user, "command": list(command), **options})
        return _single_user_reply(answered=True)

    monkeypatch.setattr(rb, "_resolve_postgres_binary", lambda name: f"/usr/bin/{name}")
    monkeypatch.setattr(rb, "_run_as_user", run_as_user)

    rb.set_postgres_admin_password(tmp_path)

    (call,) = calls
    password = rb._admin_password()
    assert call["user"] == "postgres"
    # Single-user mode: no login, no socket, so it works whatever password the role had.
    assert call["command"] == ["/usr/bin/postgres", "--single", "-D", str(tmp_path), "postgres"]
    statements = call["input_text"]
    assert 'ALTER ROLE "postgres" WITH LOGIN PASSWORD \'SCRAM-SHA-256$4096:' in statements
    assert password not in statements and password not in " ".join(call["command"])
    # The server must work the answer out: a statement echoed back cannot count as success.
    assert "".join(rb.POSTGRES_ADMIN_PASSWORD_SET_PARTS) not in statements
    assert len(password) >= 32 and rb._admin_password() == password, "one random password per start"


def test_a_start_stops_when_the_administrator_password_could_not_be_set(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sent: list[str] = []

    def run_as_user(_user: str, _command: Any, **options: Any) -> subprocess.CompletedProcess[str]:
        sent.append(options["input_text"])
        # Single-user mode exits with 0 after a failed statement and logs the statement.
        return subprocess.CompletedProcess(
            args=[], returncode=0, stdout="backend> ", stderr=f"ERROR:  role does not exist\nSTATEMENT:  {sent[-1]}"
        )

    monkeypatch.setattr(rb, "_resolve_postgres_binary", lambda name: f"/usr/bin/{name}")
    monkeypatch.setattr(rb, "_run_as_user", run_as_user)

    with pytest.raises(RuntimeError, match="event=bundled_postgres_admin_password_failed") as refused:
        rb.set_postgres_admin_password(tmp_path)

    stored_check = sent[0].split("'")[1]
    assert stored_check.startswith("SCRAM-SHA-256$")
    assert stored_check not in str(refused.value) and rb._admin_password() not in str(refused.value)
    assert "role does not exist" in str(refused.value)


def test_the_stored_password_check_is_the_scram_sha_256_form_postgresql_verifies(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """RFC 7677 section 3: user "user", password "pencil"; the stored keys must check that exchange."""

    salt = base64.b64decode("W22ZaJ0SNY7soEsUEjb6gQ==")
    monkeypatch.setattr(rb.secrets, "token_bytes", lambda _count: salt)

    scheme, rest = rb._scram_sha_256_verifier("pencil").split("$", 1)
    settings, keys = rest.split("$")
    iterations, encoded_salt = settings.split(":")
    stored_key, server_key = (base64.b64decode(part) for part in keys.split(":"))

    assert (scheme, iterations, base64.b64decode(encoded_salt)) == ("SCRAM-SHA-256", "4096", salt)
    exchange = (
        "n=user,r=rOprNGfwEbeRWgbNEkqO,"
        "r=rOprNGfwEbeRWgbNEkqO%hvYDpWUa2RaTCAfuxFIlj)hNlF$k0,s=W22ZaJ0SNY7soEsUEjb6gQ==,i=4096,"
        "c=biws,r=rOprNGfwEbeRWgbNEkqO%hvYDpWUa2RaTCAfuxFIlj)hNlF$k0"
    ).encode("ascii")
    server_signature = hmac.digest(server_key, exchange, "sha256")
    assert base64.b64encode(server_signature).decode("ascii") == "6rriTRBi23WpRR/wtup+mMhUZUn/dB5nLTJRsjl95G4="
    client_proof = base64.b64decode("dHzbZapWIk4jUhN+Ute9ytag9zjfMHgsqmmiz7AndVQ=")
    client_signature = hmac.digest(stored_key, exchange, "sha256")
    client_key = bytes(proof ^ signature for proof, signature in zip(client_proof, client_signature))
    assert hashlib.sha256(client_key).digest() == stored_key


class _SeedingServer:
    """psycopg.connect for seeding: every connection made, with its keyword settings, and every statement."""

    def __init__(self, existing_roles: tuple[str, ...] = ("postgres",)) -> None:
        self.existing_roles = existing_roles
        self.connections: list[tuple[str, dict[str, Any]]] = []
        self.statements: list[tuple[str, str]] = []

    def connect(self, dsn: str, **settings: Any) -> "_SeedingConnection":
        self.connections.append((dsn, settings))
        return _SeedingConnection(self, dsn)


class _SeedingConnection:
    def __init__(self, server: _SeedingServer, dsn: str) -> None:
        self._server, self._dsn, self._found = server, dsn, None

    def __enter__(self) -> "_SeedingConnection":
        return self

    def __exit__(self, *_error: object) -> None:
        return None

    def cursor(self) -> "_SeedingConnection":
        return self

    def execute(self, query: Any, params: Any = None) -> None:
        rendered = query.as_string(None) if hasattr(query, "as_string") else str(query)
        self._server.statements.append((self._dsn, rendered))
        self._found = (1,) if "pg_roles" in rendered and params[0] in self._server.existing_roles else None

    def fetchone(self) -> Any:
        return self._found


def _admin_connections(server: _SeedingServer) -> list[tuple[str, dict[str, Any]]]:
    return [(dsn, settings) for dsn, settings in server.connections if dsn.startswith("postgresql://postgres@")]


def test_seeding_logs_in_as_the_administrator_with_this_starts_password(monkeypatch: pytest.MonkeyPatch) -> None:
    import psycopg

    server = _SeedingServer()
    monkeypatch.setattr(psycopg, "connect", server.connect)

    rb.seed_postgres_from_targets([_target("mgr", "pw1", "manager_db"), _target("gw", "pw2", "state_db")])

    admin = _admin_connections(server)
    assert [dsn for dsn, _ in admin] == [
        "postgresql://postgres@127.0.0.1:5432/postgres",
        "postgresql://postgres@127.0.0.1:5432/manager_db",
        "postgresql://postgres@127.0.0.1:5432/state_db",
    ]
    # The password travels beside the address, never in it, so the address is safe to log.
    assert all(settings.get("password") == rb._admin_password() for _, settings in admin)
    assert all(rb._admin_password() not in dsn for dsn, _ in server.connections)
    created = [text for _, text in server.statements if text.startswith("CREATE ROLE")]
    assert created == ['CREATE ROLE "mgr" LOGIN PASSWORD \'pw1\'', 'CREATE ROLE "gw" LOGIN PASSWORD \'pw2\'']


def test_a_connection_string_that_names_the_administrator_makes_its_password_the_administrators(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import psycopg

    server = _SeedingServer()
    monkeypatch.setattr(psycopg, "connect", server.connect)

    rb.seed_postgres_from_targets([_target("postgres", "operator-pw", "team_agents")])

    first, second = _admin_connections(server)
    assert first[1]["password"] == rb._admin_password()
    assert ("postgresql://postgres@127.0.0.1:5432/postgres",
            'ALTER ROLE "postgres" WITH LOGIN PASSWORD \'operator-pw\'') in server.statements
    # The role's password changed on the first connection, so the next one must use the new one.
    assert second == ("postgresql://postgres@127.0.0.1:5432/team_agents", {"autocommit": True, "password": "operator-pw"})


@pytest.mark.parametrize("password", [None, ""])
def test_a_connection_string_without_a_password_is_refused_before_anything_starts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, password: str | None
) -> None:
    import psycopg

    target = _target("team", password)
    refusal = rb.passwordless_login_refusal([target, _target("other", "has-one")])
    assert refusal is not None and "'team'" in refusal and "'other'" not in refusal
    assert "POSTGRES_DSN" in refusal and "event=bundled_postgres_password_required users=team" in refusal
    assert rb.passwordless_login_refusal([_target()]) is None and rb.passwordless_login_refusal([]) is None

    # Seeding never creates a role anyone could use without a password.
    monkeypatch.setattr(psycopg, "connect", lambda *_args, **_kwargs: pytest.fail("no connection may be made"))
    with pytest.raises(RuntimeError, match="event=bundled_postgres_password_required"):
        rb.seed_postgres_from_targets([target])

    # The launcher refuses with the reason before it starts PostgreSQL, NATS or the runtime.
    config = GatewayInstanceConfig.create(
        instance_name="bundle-audit",
        instance_root=str(tmp_path / "instance"),
        team_id="team_bundle",
        timezone="UTC",
        manager_storage_backend="postgres",
    )
    dsn = "postgresql://team@127.0.0.1:5432/team_agents" if password is None else "postgresql://team:@127.0.0.1:5432/team_agents"
    for started in ("start_postgres", "start_local_nats", "prepare_bundle_config"):
        monkeypatch.setattr(rb, started, lambda *_args, **_kwargs: pytest.fail("nothing may start"))
    with caplog.at_level(logging.ERROR):
        code = rb.run_supervised_bundle(config=config, runtime_env={"POSTGRES_DSN": dsn}, env_path=None, gateway_args=[])
    assert code == 2
    assert "Bundle launch refused." in caplog.text and "event=bundled_postgres_password_required" in caplog.text


def test_the_server_is_started_with_the_bundles_login_rules_and_password_storage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    started: list[list[str]] = []
    monkeypatch.setattr(rb, "initialize_postgres_data_dir", lambda: None)
    monkeypatch.setattr(rb, "_bundle_paths", lambda: SimpleNamespace(postgres_data=tmp_path / "pg data"))
    monkeypatch.setattr(rb, "_resolve_postgres_binary", lambda name: f"/usr/bin/{name}")
    monkeypatch.setattr(rb, "_postgres_environment", lambda: {"PATH": "/usr/bin"})
    monkeypatch.setattr(rb, "_wait_for_postgres_pm_ready", lambda **_kwargs: None)
    monkeypatch.setattr(rb, "_wait_for_ready", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(rb.subprocess, "Popen", lambda command, **_kwargs: started.append(command) or SimpleNamespace())

    rb.start_postgres()

    shell_command = started[0][-1]
    # Given on the command line, so a setting saved in the data folder cannot point elsewhere.
    assert f"-c 'hba_file={tmp_path / 'pg data' / 'pg_hba.conf'}'" in shell_command
    assert "-c password_encryption=scram-sha-256" in shell_command
    assert "-h 127.0.0.1" in shell_command, "the server still listens on loopback only"


def _postgres_server_binary(name: str) -> str | None:
    found = shutil.which(name)
    if found:
        return found
    candidates = sorted(Path("/usr/lib/postgresql").glob(f"*/bin/{name}"), reverse=True)
    return str(candidates[0]) if candidates else None


def _free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return int(probe.getsockname()[1])


class _WithoutVector:
    """A psycopg cursor that leaves out pgvector, which a test machine's PostgreSQL may not have."""

    @staticmethod
    def factory() -> Any:
        import psycopg

        class Cursor(psycopg.Cursor[Any]):
            def execute(self, query: Any, params: Any = None, **options: Any) -> Any:
                if "CREATE EXTENSION" in str(query):
                    return self
                return super().execute(query, params, **options)

        return Cursor


needs_real_postgresql = pytest.mark.skipif(
    _postgres_server_binary("initdb") is None
    or _postgres_server_binary("postgres") is None
    or (hasattr(os, "geteuid") and os.geteuid() == 0),
    reason="needs PostgreSQL server programs (initdb, postgres), which do not run as root",
)


def _earlier_release_database(monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path, int]:
    """A real database made the old way (password-free logins, no administrator password), and the bundle pointed at it.

    Returns its service root, its data folder and the port the bundle will use. The launcher
    runs PostgreSQL's programs as the ``postgres`` user with ``su``; a test runs them as itself.
    """

    import tempfile

    # A socket path must stay short, so the database lives in a short temporary folder.
    root = Path(tempfile.mkdtemp(prefix="uapg", dir="/var/tmp"))
    data = root / "postgres" / "data"
    data.parent.mkdir(parents=True)
    port = _free_port()
    real_run, real_popen = subprocess.run, subprocess.Popen
    initdb = _postgres_server_binary("initdb")
    assert initdb is not None
    real_run(
        [initdb, "-D", str(data), "--username", "postgres", "--auth-local", "trust", "--auth-host", "trust"],
        check=True,
        capture_output=True,
    )
    monkeypatch.setenv("TEAM_BUNDLE_SERVICE_ROOT", str(root))
    monkeypatch.setattr(rb, "INTERNAL_POSTGRES_PORT", port)
    monkeypatch.setattr(rb, "_ensure_tree_owner", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(rb.shutil, "chown", lambda *_args, **_kwargs: None)

    def run_as_user(_user: str, command: Any, *, env: Any = None, capture_output: bool = True,
                    input_text: str | None = None) -> subprocess.CompletedProcess[str]:
        return real_run(list(command), check=False, capture_output=capture_output, text=True, input=input_text)

    def popen(command: Any, **options: Any) -> Any:
        if list(command[:5]) == ["su", "-s", "/bin/sh", "postgres", "-c"]:
            return real_popen(["/bin/sh", "-c", command[5]], **options)
        return real_popen(command, **options)

    monkeypatch.setattr(rb, "_run_as_user", run_as_user)
    monkeypatch.setattr(rb.subprocess, "Popen", popen)
    return root, data, port


@needs_real_postgresql
def test_a_data_folder_of_another_postgresql_version_keeps_its_login_rules(monkeypatch: pytest.MonkeyPatch) -> None:
    """The 15-to-18 migration reads such a folder with the old version and its old rules, so a refused start changes nothing."""

    root, data, _port = _earlier_release_database(monkeypatch)
    try:
        (data / "PG_VERSION").write_text("9\n", encoding="utf-8")
        rules_before = (data / "pg_hba.conf").read_bytes()

        with pytest.raises(RuntimeError, match="event=bundled_postgres_admin_password_failed") as refused:
            rb.initialize_postgres_data_dir()

        assert "incompatible" in str(refused.value), "PostgreSQL's own reason is shown"
        assert (data / "pg_hba.conf").read_bytes() == rules_before
    finally:
        shutil.rmtree(root, ignore_errors=True)


@needs_real_postgresql
def test_a_real_database_from_an_earlier_release_refuses_password_free_logins_after_the_start(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The whole start against a real server, on a database made the old way (password-free, no administrator password)."""

    import psycopg

    root, _data, port = _earlier_release_database(monkeypatch)
    real_connect = psycopg.connect
    server = None
    try:
        server = rb.start_postgres()
        for password_free in (
            f"postgresql://postgres@127.0.0.1:{port}/postgres",  # loopback TCP
            f"host=/tmp port={port} user=postgres dbname=postgres",  # the local socket
        ):
            with pytest.raises(psycopg.OperationalError):
                real_connect(password_free, connect_timeout=10)
        with pytest.raises(psycopg.OperationalError):
            real_connect(rb._admin_dsn("postgres"), password="not-the-password", connect_timeout=10)

        with real_connect(rb._admin_dsn("postgres"), password=rb._admin_password(), connect_timeout=10) as admin:
            has_vector = admin.execute("SELECT 1 FROM pg_available_extensions WHERE name = 'vector'").fetchone()
        if not has_vector:
            monkeypatch.setattr(
                psycopg, "connect",
                lambda dsn, **settings: real_connect(dsn, cursor_factory=_WithoutVector.factory(), **settings),
            )
        target = rb.BundlePostgresTarget(
            dsn=f"postgresql://team_audit:team-secret@127.0.0.1:{port}/team_agents",
            database_name="team_agents",
            username="team_audit",
            password="team-secret",
        )
        rb.seed_postgres_from_targets([target])
        rb.seed_postgres_from_targets([target])  # every later start: the role and the database exist

        with real_connect(target.dsn, connect_timeout=10) as team:
            assert team.execute("SELECT current_user").fetchone() == ("team_audit",)
        with pytest.raises(psycopg.OperationalError):
            real_connect(target.dsn.replace("team-secret", "wrong"), connect_timeout=10)
        with pytest.raises(psycopg.OperationalError):
            real_connect(f"postgresql://team_audit@127.0.0.1:{port}/team_agents", connect_timeout=10)
    finally:
        if server is not None:
            rb.terminate_process(server, "postgres", timeout_seconds=20.0)
        shutil.rmtree(root, ignore_errors=True)


# -- 2 and 3. the installation authority ------------------------------------------------------------

NOW = datetime(2026, 12, 1, 12, 0, tzinfo=timezone.utc)
GATEWAY_CALL = SimpleNamespace(certificate=SimpleNamespace(roles=frozenset({"gateway"})),
                               frame=SimpleNamespace(kind="hosts.retire"))


class _Bucket:
    """UA1_CERTS without a server; ``failing`` names a key whose next write fails once."""

    def __init__(self) -> None:
        self.values: dict[str, bytes] = {}
        self.failing: str | None = None

    async def get(self, key: str) -> Any:
        if key not in self.values:
            raise KeyNotFoundError
        return SimpleNamespace(value=self.values[key])

    async def put(self, key: str, value: bytes) -> None:
        if key == self.failing:
            self.failing = None
            raise TimeoutError("the server did not answer")
        self.values[key] = value


def _started_authority(tmp_path: Path) -> tuple[InstallationAuthority, _Bucket, Any]:
    """An authority holding its own certificate and one worker host's, without a NATS server."""

    layout = InstanceLayout.at(tmp_path / "instance")
    authority_keys, _ = host_keys.ensure_authority_keys(layout, "install-audit")
    own_keys, _ = host_keys.ensure_host_keys(layout, AUTHORITY_RUNTIME)
    worker_keys, _ = host_keys.ensure_host_keys(layout, "worker-1")
    bundle = BootstrapBundle("install-audit", ((authority_keys.key_id, authority_keys.public_key_text),), partitions=8)
    write_bundle(layout.trust_bootstrap_path, bundle)
    authority = InstallationAuthority(layout, authority_keys, own_keys, partitions=8, queues=TEST_QUEUE_LIMITS,
                                      clock=lambda: NOW)
    authority._trust = PersistentTrustStore.open(bundle, layout.host_trust_dir(AUTHORITY_RUNTIME), NOW)
    bucket = _Bucket()
    authority._records = AsyncMock(return_value=bucket)  # type: ignore[method-assign]
    authority._teams, authority._started = ("team_a",), True
    authority._forgotten_at = authority._dlq_swept_at = NOW  # those upkeep steps need a server
    revocations = authority.revocations_record(sequence=1, revocation_epoch=1, entries=[], issued=NOW)
    authority._trust.add(json.dumps(revocations).encode(), now=NOW)
    authority._revocations = revocations
    own = authority.certificate_record(authority._own_request(("team_a",)), epoch=1, revocation_epoch=1, issued=NOW)
    worker = authority.certificate_record(
        CertificateRequest(runtime="worker-1", teams=("team_a",), roles=("worker_host",), agent_types=("helper",),
                           session_limit=1, connection_class="connected", key_id=worker_keys.key_id,
                           public_key=worker_keys.public_key_text,
                           nats_public_key=NatsSigningKey.generate("user").public_key),
        epoch=1, revocation_epoch=1, issued=NOW)
    for record in (own, worker):
        authority._trust.add(json.dumps(record).encode(), now=NOW)
    authority._own = own
    worker_certificate = authority._trust.store.host_certificate("install-audit", "worker-1", 1)
    assert worker_certificate is not None
    return authority, bucket, worker_certificate


def _retire(authority: InstallationAuthority, runtime: str) -> dict[str, Any]:
    body = SimpleNamespace(runtime=runtime, reason=MISSING, actor_person_id="person_admin")
    call = SimpleNamespace(certificate=GATEWAY_CALL.certificate, frame=GATEWAY_CALL.frame, require_body=lambda _model: body)
    return asyncio.run(authority.answer_hosts_retire(call))


def _listed_certificates(record: Mapping[str, Any]) -> set[str]:
    return {str(entry["certificate_id"]) for entry in record["body"]["entries"]}


def test_the_authority_refuses_to_retire_its_own_host(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    authority, bucket, worker = _started_authority(tmp_path)
    own = authority._trust.store.host_certificate("install-audit", AUTHORITY_RUNTIME, 1)
    assert own is not None

    with caplog.at_level(logging.WARNING):
        reply = _retire(authority, AUTHORITY_RUNTIME)

    assert reply["outcome"] == "not_allowed" and "cannot be retired" in reply["message"]
    assert "event=authority_self_retire_refused" in caplog.text
    # Nothing was revoked or recorded: the authority still answers with a certificate hosts accept.
    assert not authority._trust.store.revoked(own)
    assert _listed_certificates(authority._revocations) == set() and bucket.values == {}
    assert not authority._joins.is_retired(AUTHORITY_RUNTIME)
    assert not authority._ledger.is_nats_key_revoked(own.nats_public_key)
    with pytest.raises(ValueError, match="cannot be retired"):
        asyncio.run(authority.retire_host(AUTHORITY_RUNTIME, now=NOW))

    # Every other host is retired as before.
    reply = _retire(authority, "worker-1")
    assert reply["outcome"] == "ok" and reply["revoked_certificate_ids"] == [worker.certificate_id]
    assert authority._trust.store.revoked(worker) and authority._joins.is_retired("worker-1")
    assert _listed_certificates(json.loads(bucket.values["revocations.install-audit"])) == {worker.certificate_id}


def test_a_revocation_whose_write_failed_is_written_again_at_the_next_check(tmp_path: Path) -> None:
    authority, bucket, worker = _started_authority(tmp_path)
    bucket.failing = "revocations.install-audit"

    with pytest.raises(TimeoutError):
        asyncio.run(authority.retire_host("worker-1", now=NOW))
    assert "revocations.install-audit" not in bucket.values, "other hosts have not learned of the revocation"

    later = NOW + timedelta(minutes=1)
    assert authority._revocations_due(later), "not six hours later: the kept record never reached the bucket"
    asyncio.run(authority.upkeep(later))

    assert _listed_certificates(json.loads(bucket.values["revocations.install-audit"])) == {worker.certificate_id}
    assert not authority._revocations_due(later + timedelta(minutes=1)), "once written, the usual six hours apply"


# -- 4. the OpenShell handshake secret file ---------------------------------------------------------


def _openshell_secret(root: Path, env: Mapping[str, str] | None = None) -> str:
    return lh._managed_openshell_secret(
        SimpleNamespace(instance_root_path=root), env or {}, lh.OPENSHELL_HANDSHAKE_SECRET_ENV,
        lh.OPENSHELL_HANDSHAKE_SECRET_FILENAME,
    )


def test_the_openshell_secret_file_is_never_readable_by_other_users(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    secret_file = tmp_path / "runtime" / "openshell" / lh.OPENSHELL_HANDSHAKE_SECRET_FILENAME
    previous_umask = os.umask(0o022)
    try:
        # A file created readable by others and narrowed afterwards stays readable when narrowing fails.
        monkeypatch.setattr(Path, "chmod", lambda *_args, **_kwargs: (_ for _ in ()).throw(PermissionError("denied")))
        value = _openshell_secret(tmp_path)
    finally:
        os.umask(previous_umask)

    assert len(value) == 64 and secret_file.read_text(encoding="utf-8") == f"{value}\n"
    assert stat.S_IMODE(secret_file.stat().st_mode) == 0o600
    assert _openshell_secret(tmp_path) == value, "the next start reads the same secret"


def test_an_empty_openshell_secret_file_is_replaced_not_handed_on(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    secret_file = tmp_path / "runtime" / "openshell" / lh.OPENSHELL_HANDSHAKE_SECRET_FILENAME
    secret_file.parent.mkdir(parents=True)
    secret_file.write_text("\n", encoding="utf-8")  # a start that stopped between creating and writing it

    with caplog.at_level(logging.WARNING):
        value = _openshell_secret(tmp_path)

    assert len(value) == 64 and secret_file.read_text(encoding="utf-8").strip() == value
    assert "event=openshell_secret_file_empty" in caplog.text


def test_an_openshell_secret_file_of_an_earlier_release_is_limited_to_its_owner(tmp_path: Path) -> None:
    secret_file = tmp_path / "runtime" / "openshell" / lh.OPENSHELL_HANDSHAKE_SECRET_FILENAME
    secret_file.parent.mkdir(parents=True)
    secret_file.write_text("kept-secret\n", encoding="utf-8")
    secret_file.chmod(0o644)

    assert _openshell_secret(tmp_path) == "kept-secret"
    assert stat.S_IMODE(secret_file.stat().st_mode) == 0o600
    # The operator's own value still wins and writes nothing.
    assert _openshell_secret(tmp_path / "other", {lh.OPENSHELL_HANDSHAKE_SECRET_ENV: "from-operator"}) == "from-operator"
    assert not (tmp_path / "other").exists()


# -- 5. a start interrupted while its services get ready --------------------------------------------


class _RunningProcess:
    returncode = None
    pid = 0

    def poll(self) -> None:
        return None


def test_ctrl_c_while_a_service_gets_ready_stops_the_services_already_started(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The local NATS server runs in its own session: left running, it keeps its ports for the next start."""

    config = GatewayInstanceConfig.create(
        instance_name="audit", instance_root=str(tmp_path / "instance"), team_id="team_test", timezone="UTC"
    )
    config_path = config.save(tmp_path / "instance" / "instance_config.yaml")
    monkeypatch.setenv("SECURE_TOOL_BROKER_TOKEN", "root")
    monkeypatch.delenv("TEAM_LOCAL_NATS_ENABLED", raising=False)
    monkeypatch.setattr(sys, "argv", ["launch_headless.py", "--config", str(config_path)])
    nats, sealbox = _RunningProcess(), _RunningProcess()
    stopped: list[tuple[object, str]] = []

    def interrupted(_config: Any, env: Any) -> None:
        raise KeyboardInterrupt

    for name, replacement in {
        "build_activity_collector_command": lambda _path: ["ua-telemetry", "serve"],
        "validate_runtime_layout": lambda _config: None,
        "use_process_timezone": lambda _env: None,
        "start_local_nats": lambda **_kwargs: nats,
        "ensure_managed_sealbox_service": lambda _config, env: SimpleNamespace(process=sealbox),
        "ensure_openshell_gateway": interrupted,
        "terminate_process": lambda process, name, **_kwargs: stopped.append((process, name)),
        "run_supervised": lambda **_kwargs: pytest.fail("no service may start"),
    }.items():
        monkeypatch.setattr(lh, name, replacement)
    monkeypatch.setattr(message_hosts, "start_installation_authority", lambda *_a, **_k: pytest.fail("not reached"))

    with pytest.raises(KeyboardInterrupt):
        lh.main()

    assert stopped == [(sealbox, "Sealbox service"), (nats, "nats")]


# -- 6. a legacy-SSE MCP archive that fails part-way ------------------------------------------------

TEAM = "team_mcp_audit"


def _legacy_record(connection_id: str, name: str) -> str:
    return json.dumps({
        "connection_id": connection_id,
        "lifecycle": "active",
        "descriptor": {"connection_name": name, "source": "static_global", "transport": "legacy_sse",
                       "server_url_env": "OLD_MCP_SERVER_URL"},
    })


def test_a_part_way_archive_still_tells_administrators_about_every_record_it_moved(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "instance"
    GatewayInstanceConfig.create(
        instance_name="mcp-audit", instance_root=str(root), team_id=TEAM, timezone="UTC"
    ).save(root / "instance_config.yaml")
    config = GatewayInstanceConfig.load_for_process(root / "instance_config.yaml")
    paths = resolve_mcp_connection_paths(config.instance_root_path)
    paths.records.mkdir(parents=True)
    first, second = "mcp_conn_alpha_1111111111111111", "mcp_conn_beta_2222222222222222"
    (paths.records / f"{first}.json").write_text(_legacy_record(first, "alpha"), encoding="utf-8")
    (paths.records / f"{second}.json").write_text(_legacy_record(second, "beta"), encoding="utf-8")
    archive_dir = paths.root / RETIRED_LEGACY_SSE_DIRNAME
    real_replace = os.replace

    def replace_all_but_the_second(source: Any, target: Any) -> None:
        if Path(source).name == f"{second}.json":
            raise PermissionError(13, "Permission denied", str(source))
        real_replace(source, target)

    monkeypatch.setattr(mcp_legacy_sse_cleanup.os, "replace", replace_all_but_the_second)
    with pytest.raises((RuntimeError, OSError)) as stopped:
        retire_legacy_sse_mcp_records_for_launch(config)

    # The first record is gone from records/, so only the note of it can still reach administrators.
    assert (archive_dir / f"{first}.json").is_file() and not (paths.records / f"{first}.json").exists()
    noted = json.loads((archive_dir / PENDING_NOTICE_FILENAME).read_text(encoding="utf-8"))["records"]
    assert [record["connection_id"] for record in noted] == [first]
    # The launch is refused with what to do (the launcher reports a RuntimeError), not ended by a traceback.
    assert isinstance(stopped.value, RuntimeError)
    assert "event=upgrade_retired_legacy_sse_mcp_archive_failed" in str(stopped.value)
    assert f"{second}.json" in str(stopped.value) and "start again" in str(stopped.value)

    monkeypatch.setattr(mcp_legacy_sse_cleanup.os, "replace", real_replace)
    retired = retire_legacy_sse_mcp_records_for_launch(config)

    assert [record.connection_id for record in retired] == [second]
    assert not (archive_dir / PENDING_NOTICE_FILENAME).exists(), "the notice was stored"
    notices = [
        notice
        for notice, _read in AccessRepository(config.resolve_manager_storage_settings()).notices_for(
            TEAM, person_id="person_admin", roles=(PERSON_ROLE_ADMIN,))
        if notice.kind is AccessNoticeKind.MCP_LEGACY_SSE_RETIRED
    ]
    assert len(notices) == 1 and "alpha" in notices[0].summary and "beta" in notices[0].summary
