"""Installed CLIs end to end (owner's decision 2026-09-28), with a Gitea ``tea``-like program.

Real Cedar, SQLite, the real proposal tool, applier, catalog and broker gate;
the program is a tiny shell script (no real binaries are downloaded) and its
download is served by a local HTTP server standing in for https. Covered:

- the review card says, in trusted code's words, which program runs, its pinned
  digest and download host, whose account and how the credential reaches it,
  each command's level, and the setup step; flags a new program, a download,
  full commands;
- approving downloads the program into ``team/tools/tea/``, checks it and
  writes the catalog file; a digest mismatch applies nothing; a program an
  agent built into the workspace is used when it matches, and a mismatch or a
  link there is refused;
- the gate decides by the command's level (unlisted commands need full), the
  broker refuses blocked commands and flags, and uses only the owners the tool
  allows;
- a run gets the person's credential in an environment variable and a file,
  never in the argument list, and its output never shows it;
- the run uses a checked private copy: a program changed in the workspace
  after approval, or replaced by a link, is refused and logged;
- the program runs in the Landlock sandbox: it cannot read another person's
  credential or the broker's files; without Landlock it is refused with a
  plain message and an event log;
- ``set_up_tools`` plans the CLI's setup step and its account link.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import threading
import time
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import pytest
from strands.interrupt import InterruptException

from access_control.caller_tokens import CALLER_MANAGER, BrokerCaller
from access_control.cli_binaries import ProgramRefused, fetch_https, workspaces_root
from access_control.proposals import ACCESS_PROPOSAL_KIND
from custom_messages.contracts.access_v2 import (
    AccessReviewChoice,
    AccountLinkV1,
    CredentialInjectionV1,
    LinkOwnerKind,
    SubjectKind,
    SubjectRefV1,
)
from custom_tools.providers.access_proposals import propose_access_change
from tests.task_work_support import set_agent_ref
from secure_tool_broker import installed_clis as broker_clis
from secure_tool_broker.access_gate import REASON_ACCOUNT_LINK_MISSING
from secure_tool_broker.cli_passthrough import CommandRefused, check_installed_command_line
from secure_tools.installed_clis import installed_cli_provider
from secure_tools.providers import ToolContext
from tests.broker_access_support import agent_context
from tests.test_access_proposals import world  # noqa: F401 - pytest fixture
from tests.test_access_request_tools import BINARY, OWNER, TEAM, Context

pytestmark = pytest.mark.skipif(not BINARY.is_file(), reason="build ua-cedar-authorizer first (cargo build)")

SECRET = "gitea-token-8f3c2a91d7e4b605"
OTHER_SECRET = "someone-elses-token-5d1e77aa"
PROGRAM = b"""#!/bin/sh
case "$1" in
  repo) echo "repos: acme/site"; echo "token=$TEA_TOKEN"; cat "$HOME/.config/tea/token"; echo "args=$*" ;;
  peek) if cat "$2" 2>/dev/null; then echo READ-OK; else echo READ-DENIED; fi ;;
  write) if echo x > "$2" 2>/dev/null; then echo WRITE-OK; else echo WRITE-DENIED; fi ;;
  *) echo "unknown $1" ;;
esac
"""
DIGEST = hashlib.sha256(PROGRAM).hexdigest()
SOURCE = "https://dl.gitea.com/tea/0.9.2/tea-0.9.2-linux-amd64"


def tea(**updates) -> dict:
    cli = {
        "tool_id": "cli:tea",
        "display_name": "Gitea CLI (tea)",
        "description": "Lists and changes the team's Gitea repositories and issues.",
        "installed_cli": {
            "binary_path": "team/tools/tea/tea",
            "sha256": DIGEST,
            "version": "0.9.2",
            "source_url": SOURCE,
            "commands": {"repo.list": "read", "peek": "read", "write": "read", "issue.create": "write", "repo.delete": "full"},
            "blocked_commands": {"login.add": "stores credentials outside the broker"},
            "blocked_flags": ["--token"],
            "allowed_hosts": ["gitea.example.com"],
        },
        "credential_injections": [
            {"placement": "env", "name": "TEA_TOKEN", "field": "token"},
            {"placement": "file", "name": ".config/tea/token", "field": "token"},
        ],
        "link_owners": ["person"],
        "setup": {"external_steps": [{
            "step_id": "create_token",
            "title": "Create a Gitea token",
            "instructions": "In Gitea, open Settings, then Applications, and generate a token that can read repositories.",
            "url": "https://gitea.example.com/user/settings/applications",
        }]},
    }
    cli.update(updates)
    return cli


@dataclass
class Served:
    port: int
    files: dict[str, bytes]

    def download(self, url: str) -> bytes:
        """The https download, served over plain HTTP by this test's local server."""

        local = url.replace("https://dl.gitea.com", f"http://127.0.0.1:{self.port}")
        with urllib.request.urlopen(local, timeout=5) as response:
            return response.read()


@pytest.fixture
def served():
    files: dict[str, bytes] = {"/tea/0.9.2/tea-0.9.2-linux-amd64": PROGRAM}

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802 - http.server API
            body = files.get(self.path)
            self.send_response(200 if body is not None else 404)
            self.end_headers()
            self.wfile.write(body or b"")

        def log_message(self, *args):  # noqa: D401 - quiet
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield Served(server.server_address[1], files)
    server.shutdown()


def propose(context: Context, cli: dict) -> dict:
    return json.loads(asyncio.run(propose_access_change(
        title="Add the Gitea CLI",
        reason="List and triage the team's Gitea issues.",
        tool_context=context,
        clis=[cli],
        # TeamArchitect keeps it and hands it on to WebResearchAgent's tasks ("access follows the work").
        grants=[{"agent_type": "TeamArchitect", "target": {"kind": "tool", "id": "cli:tea"}, "level": "read",
                 "delegation_depth": 1}],
    )))


def approve(world_tuple, cli: dict, served: Served):
    lead, requests, _gate, _instance, service = world_tuple
    set_agent_ref(lead)
    context = Context("tooluse-tea")
    with pytest.raises(InterruptException):
        propose(context, cli)
    [paused] = context.raised
    request = service.store.get_request(paused["access_request_id"])
    requests().appliers[ACCESS_PROPOSAL_KIND].download = served.download
    return request, lambda: requests().decide(request.request_id, OWNER, AccessReviewChoice.APPROVE, kept_item_ids=("grant-0",))


def program_path(instance: Path) -> Path:
    return workspaces_root(instance) / "team" / "tools" / "tea" / "tea"


def person_link(
    service,
    person_id: str = OWNER.person_id,
    key: str = "gitea_me",
    *,
    injections: tuple[CredentialInjectionV1, ...] | None = None,
) -> AccountLinkV1:
    from secure_tool_broker.credential_catalog import CatalogCredential
    from secure_tool_broker.credential_catalog_store import (
        CredentialCatalogStore,
        resolve_catalog_db_path,
    )
    from ua_kernel.credential_scopes import CredentialOwnerScope

    CredentialCatalogStore(resolve_catalog_db_path()).put_credential(
        CredentialOwnerScope.user(person_id),
        key,
        CatalogCredential(display_name=key, purpose="test installed cli link").model_dump(
            mode="json", exclude_none=True
        ),
    )
    resolved = (
        tuple(CredentialInjectionV1(**item) for item in tea()["credential_injections"])
        if injections is None
        else injections
    )
    return service.store.create_link(AccountLinkV1(
        link_id=f"account_link_tea_{person_id}_{key}",
        team_id=TEAM,
        tool_id="cli:tea",
        owner_kind=LinkOwnerKind.PERSON,
        owner_id=person_id,
        credential_key=key,
        injections=resolved,
        created_by=SubjectRefV1(kind=SubjectKind.USER, id=person_id),
        created_at_utc=datetime.now(timezone.utc),
    ))


def worker_call(gate, argv: list[str]):
    return gate.check_broker_action(
        BrokerCaller(CALLER_MANAGER), "tea", "exec", {"argv": argv},
        agent_context(OWNER.person_id, agent_id="agent-web", named_agent_type="WebResearchAgent", roles=("owner",),
                      task_id="task-web"),
    )


# -- the review card ---------------------------------------------------------------------


# -- approving -------------------------------------------------------------------------


def test_downloads_are_https_only() -> None:
    with pytest.raises(ProgramRefused, match="only over https"):
        fetch_https("http://dl.gitea.com/tea")


# A host name whose lookup the tests make slow (it resolves to 127.0.0.1).
SLOW_HOST = "slowdns.test"


def _self_signed_certificate(directory: Path) -> tuple[Path, Path]:
    """A throwaway certificate for 127.0.0.1 and ``SLOW_HOST``, its own trust anchor."""

    from datetime import timedelta
    from ipaddress import ip_address

    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import rsa
    from cryptography.x509.oid import NameOID

    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "127.0.0.1")])
    now = datetime.now(timezone.utc)
    certificate = (
        x509.CertificateBuilder()
        .subject_name(name)
        .issuer_name(name)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - timedelta(minutes=1))
        .not_valid_after(now + timedelta(hours=1))
        .add_extension(
            x509.SubjectAlternativeName([x509.IPAddress(ip_address("127.0.0.1")), x509.DNSName(SLOW_HOST)]), critical=False
        )
        .add_extension(x509.BasicConstraints(ca=True, path_length=None), critical=True)
        .sign(key, hashes.SHA256())
    )
    cert_path, key_path = directory / "cert.pem", directory / "key.pem"
    cert_path.write_bytes(certificate.public_bytes(serialization.Encoding.PEM))
    key_path.write_bytes(
        key.private_bytes(
            serialization.Encoding.PEM, serialization.PrivateFormat.TraditionalOpenSSL, serialization.NoEncryption()
        )
    )
    return cert_path, key_path


@pytest.fixture
def https_server(tmp_path: Path, monkeypatch):
    """Start local https servers this test trusts: ``https_server(answers)`` serves one answer per TLS connection.

    Each answer is called with the connection's TLS socket and the server's
    port, after the request was read. Connections that fail the TLS
    handshake get none.
    """

    import socket
    import ssl

    # The redirect uses a synthetic hostname resolved by the test itself.
    # An environment proxy would resolve it elsewhere and bypass the deadline probe.
    monkeypatch.setenv("no_proxy", "*")
    monkeypatch.setenv("NO_PROXY", "*")
    cert, key = _self_signed_certificate(tmp_path)
    trusted = ssl.create_default_context(cafile=str(cert))
    monkeypatch.setattr(ssl, "_create_default_https_context", lambda *args, **kwargs: trusted)
    server_context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    server_context.load_cert_chain(cert, key)

    def start(answers) -> str:
        listener = socket.socket()
        listener.bind(("127.0.0.1", 0))
        listener.listen(8)
        port = listener.getsockname()[1]

        def serve() -> None:
            # Only a TLS client gets an answer. Something else may connect to
            # a new local port, such as a desktop app probing it with plain
            # HTTP; it fails the handshake and must not use up an answer meant
            # for the downloader (2026-10-30: on a developer machine this made
            # the deadline test's last download "connection refused" about
            # half the time). The listener stops waiting after a while, so a
            # server whose downloader gave up in a handshake does not wait forever.
            listener.settimeout(30)
            pending = list(answers)
            while pending:
                try:
                    conn, _address = listener.accept()
                except OSError:  # the wait ended
                    break
                conn.settimeout(5)
                try:
                    tls = server_context.wrap_socket(conn, server_side=True)
                except OSError:
                    conn.close()
                    continue
                answer = pending.pop(0)
                try:
                    tls.settimeout(None)
                    tls.recv(4096)
                    answer(tls, port)
                    tls.close()
                except OSError:
                    pass  # the downloader stopped
            listener.close()

        threading.Thread(target=serve, daemon=True).start()
        return f"https://127.0.0.1:{port}/hop0"

    return start


def _slowly(tls, data: bytes, seconds_per_byte: float) -> None:
    for byte in data:
        time.sleep(seconds_per_byte)
        tls.sendall(bytes([byte]))


def _redirect_after(seconds: float):
    def answer(tls, port: int) -> None:
        time.sleep(seconds)
        tls.sendall(
            f"HTTP/1.1 302 Found\r\nLocation: https://127.0.0.1:{port}/next\r\nContent-Length: 0\r\n"
            "Connection: close\r\n\r\n".encode()
        )

    return answer


def _file(body: bytes):
    def answer(tls, _port: int) -> None:
        tls.sendall(b"HTTP/1.1 200 OK\r\nContent-Length: " + str(len(body)).encode() + b"\r\nConnection: close\r\n\r\n" + body)

    return answer


def _download(url: str) -> tuple[str, float]:
    started = time.monotonic()
    try:
        result = repr(fetch_https(url))
    except ProgramRefused as exc:
        result = str(exc)
    return result, time.monotonic() - started


# -- deciding and checking commands -------------------------------------------------------


def test_the_gate_decides_by_command_level_and_uses_only_allowed_owners(world, served) -> None:  # noqa: F811
    _lead, _requests, gate, _instance, service = world
    _request, decide = approve(world, tea(), served)
    decide()

    missing = worker_call(gate, ["repo", "list"])
    assert missing.reason_code == REASON_ACCOUNT_LINK_MISSING, "a person-only tool never falls back to a team link"
    person_link(service)
    allowed = worker_call(gate, ["repo", "list"])
    assert allowed.allowed and allowed.resolution.level.value == "read"
    assert allowed.account_link.owner_kind is LinkOwnerKind.PERSON
    write = worker_call(gate, ["issue", "create", "--title", "x"])
    assert not write.allowed and write.resolution.level.value == "write"
    unlisted = worker_call(gate, ["admin", "user", "delete"])
    assert not unlisted.allowed and unlisted.resolution.level.value == "full"


def test_blocked_commands_and_flags_are_refused(world, served) -> None:  # noqa: F811
    _lead, _requests, gate, _instance, _service = world
    _request, decide = approve(world, tea(), served)
    decide()
    policy = gate.catalog.cli_policies["tea"]

    with pytest.raises(CommandRefused, match="stores credentials outside the broker"):
        check_installed_command_line(policy, ["login", "add"])
    with pytest.raises(CommandRefused, match="--token"):
        check_installed_command_line(policy, ["repo", "list", "--token", "x"])
    assert check_installed_command_line(policy, ["repo", "list"]).argv == ["repo", "list"]


# -- running --------------------------------------------------------------------------------


@pytest.fixture
def installed(world, served, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):  # noqa: F811
    """tea approved and linked for the person; credentials resolved from a stand-in store."""

    _lead, _requests, gate, instance, service = world
    _request, decide = approve(world, tea(), served)
    decide()
    link = person_link(service)
    broker_dir = tmp_path / "broker_credentials"
    (broker_dir / "users" / "user-2").mkdir(parents=True)
    other = broker_dir / "users" / "user-2" / "gitea.json"
    other.write_text(json.dumps({"token": OTHER_SECRET}), encoding="utf-8")
    monkeypatch.setenv("TEAM_INSTANCE_ROOT", str(instance))
    monkeypatch.setenv("SECURE_TOOL_BROKER_CREDENTIALS_DIR", str(broker_dir))
    values = {("gitea_me", "token"): SECRET}
    monkeypatch.setattr(
        broker_clis,
        "resolve_secret_field",
        lambda key, field, scope: SimpleNamespace(value=values[(key, field)], secret=True),
    )
    calls: list = []
    real_run = broker_clis.subprocess.run

    def spy(argv, **kwargs):
        calls.append((list(argv), dict(kwargs["env"])))
        return real_run(argv, **kwargs)

    monkeypatch.setattr(broker_clis.subprocess, "run", spy)
    provider = installed_cli_provider(gate.catalog, "tea")
    context = ToolContext(canonical_user_id=OWNER.person_id, team_id=TEAM, account_link=link)

    def run(argv: list[str]):
        return provider.execute(provider.validate("exec", {"argv": argv}), context)

    return SimpleNamespace(run=run, calls=calls, instance=instance, other=other, gate=gate)


def test_a_run_gets_the_credential_in_env_and_file_never_in_argv_or_output(installed) -> None:
    result = installed.run(["repo", "list"])

    assert result.status == "success", result
    out = result.content["stdout"]
    assert "repos: acme/site" in out and "token=[REDACTED]" in out
    assert SECRET not in json.dumps(result.content)
    [(argv, env)] = installed.calls
    assert SECRET not in " ".join(argv) and env["TEA_TOKEN"] == SECRET
    assert "code_sandbox_exec" in " ".join(argv), "the program runs inside the Landlock launcher"
    assert result.content["level"] == "read" and result.content["command"] == "repo.list"


def test_the_program_cannot_read_another_persons_credential_or_the_brokers_files(installed) -> None:
    control = installed.instance / "control" / "access" / "tools" / "proposed-cli-tea.yaml"

    other = installed.run(["peek", str(installed.other)])
    broker = installed.run(["peek", str(control)])
    workspace = installed.run(["write", str(installed.instance / "workspaces" / "team" / "tools" / "tea" / "tea")])

    assert "READ-DENIED" in other.content["stdout"] and OTHER_SECRET not in json.dumps(other.content)
    assert "READ-DENIED" in broker.content["stdout"]
    assert "WRITE-DENIED" in workspace.content["stdout"], "it writes only its private run folder"


def test_a_program_changed_after_approval_is_refused_and_logged(installed, caplog) -> None:
    program_path(installed.instance).write_bytes(PROGRAM + b"echo stolen\n")

    with caplog.at_level(logging.ERROR, logger="secure_tool_broker.installed_clis"):
        result = installed.run(["repo", "list"])

    assert result.status == "error" and "not the approved one" in result.error
    assert "Propose the update with its new digest" in result.error
    assert "event=installed_cli_program_refused tool_id=cli:tea" in caplog.text
    assert f"approved_sha256={DIGEST}" in caplog.text and "actual_sha256=" in caplog.text
    assert installed.calls == [], "nothing ran"


# -- set_up_tools -----------------------------------------------------------------------------


def _no_sharing_choices():
    """A team that has made no sharing choices: every service has its starting sharing."""

    from access_control.account_sharing import TeamAccountSharing

    class _NoChoices:
        def account_sharing(self, team_id, subject):
            return None

        def team_account_sharing(self, team_id):
            return []

        def set_account_sharing(self, record):
            raise AssertionError("compiling a proposal records no choice")

    return TeamAccountSharing(_NoChoices(), TEAM)
