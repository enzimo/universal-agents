"""Shared fixtures and builders for SSH credential, operation, and end-to-end tests.

Kept free of ``test_*.py`` imports so ``test_execution_ssh.py``, ``test_ssh_operations.py``,
and ``test_ssh_credentials.py`` share one implementation of keypair generation, local
``sshd`` harnesses, fake SSH/sudo/tailscale binaries, catalog seeding, enrolled targets,
delegated sessions, and running ``SecureToolBrokerService`` instances.
"""

from __future__ import annotations

import base64
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager, contextmanager
from datetime import datetime, timedelta, timezone
import ipaddress
import json
import os
from pathlib import Path
import shutil
import socket
import struct
import subprocess
import sys
import time
from types import SimpleNamespace
from typing import Any

import pytest

from custom_agents import access_runtime
from custom_agents.execution_control_service import ExecutionControlService
from custom_messages.contracts.access_v2 import (
    AccessLevel,
    DelegationMode,
    GrantKind,
    GrantLifetime,
    GrantV1,
    SubjectKind,
    SubjectRefV1,
    TargetKind,
    TargetRefV1,
)
from custom_tools.runtime_context import set_agent_ref
from runtime_hosting.authorization import ExecutionAccessGuard, SSHCallerContext
from custom_messages.contracts.execution_v1 import (
    ActivationRecordV2,
    EnrolledSSHTargetV1,
    ExecutionActivationKind,
    InteractiveSessionV1,
    OwnerScopeKind,
    OwnerScopeV1,
    SSHConnectionTargetV1,
    SSHDelegationBoundsV1,
    SSHTargetLifecycle,
    SSHTargetPlatform,
    enrolled_ssh_target_digest,
    ssh_interaction_resource_digest,
    ssh_public_key_sha256_fingerprint,
)
from runtime_hosting.artifacts import FilesystemArtifactStore
from runtime_hosting.ssh import (
    CatalogSSHCredentialMaterialProvider,
    CompositeSSHCredentialMaterialProvider,
    ConfiguredSSHCredentialMaterialProvider,
    SSHCredentialMaterial,
    SSHSessionBroker,
)
from runtime_hosting.ssh_network import SSHNetworkPolicy
from runtime_settings.execution import ExecutionSSHTargetSettings
from secure_tool_broker import credential_catalog
from secure_tool_broker.credential_catalog import (
    CatalogCredential,
    CatalogCredentialField,
    CatalogSourceRef,
    CredentialCatalog,
)
from secure_tool_broker.credential_catalog_store import CredentialOwnerScope
from storage.execution_control_repository import SqliteExecutionControlRepository
from tests.broker_web_support import fake_sealbox
from tests.change_approval_support import CEDAR_BINARY, owner, use_signed_contexts
from tests.execution_access_support import (
    activation as build_activation,
    execution_instance,
    execution_lead,
    fake_ssh,
    host_key_fingerprint,
    team_owner,
    write_ssh_material,
)

AGREEMENT_GUARD = ExecutionAccessGuard(authorization_enabled=False)
USER_OWNER = OwnerScopeV1(scope_kind=OwnerScopeKind.USER, owner_id="user_alice", team_id="team_alpha")
LEAD_CALLER = SSHCallerContext(agent_type="TeamArchitect", task_id="req_1", person_id="user_alice")
WORKER_CALLER = SSHCallerContext(agent_type="CodeWritingAgent", task_id="req_1", person_id="user_alice")
OTHER_WORKER = SSHCallerContext(agent_type="WebResearchAgent", task_id="req_1", person_id="user_alice")
DEFAULT_CALLER = SSHCallerContext(agent_type="TeamArchitect", task_id="task_change", person_id="user_alice")


# -- Ports, keypairs, and local sshd -------------------------------------------


def free_tcp_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def wait_for_port(port: int, timeout_seconds: float = 5.0) -> None:
    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.settimeout(0.2)
            if sock.connect_ex(("127.0.0.1", port)) == 0:
                return
        time.sleep(0.05)
    raise TimeoutError(f"Timed out waiting for local sshd on 127.0.0.1:{port}")


def sshd_binary() -> str | None:
    return shutil.which("sshd") or ("/usr/sbin/sshd" if Path("/usr/sbin/sshd").is_file() else None)


def generate_ed25519_keypair(
    directory: Path,
    *,
    name: str = "id_ed25519",
    passphrase: str = "",
) -> tuple[Path, str, str]:
    directory.mkdir(parents=True, exist_ok=True)
    key_path = directory / name
    subprocess.run(
        ["ssh-keygen", "-q", "-t", "ed25519", "-N", passphrase, "-f", str(key_path)],
        check=True,
        capture_output=True,
    )
    private_pem = key_path.read_text(encoding="utf-8")
    public_line = key_path.with_suffix(".pub").read_text(encoding="utf-8").strip()
    return key_path, private_pem, public_line


def framed_ed25519_pub(seed: bytes = b"\x09" * 32) -> str:
    wire = b"ssh-ed25519"
    blob = struct.pack(">I", len(wire)) + wire + struct.pack(">I", len(seed)) + seed
    return f"ssh-ed25519 {base64.b64encode(blob).decode('ascii')} test@host"


def current_unix_user() -> str:
    return os.environ.get("USER") or subprocess.check_output(["id", "-un"], text=True).strip()


def local_sshd_policy(*, domain: str = "localtest.example") -> SSHNetworkPolicy:
    return SSHNetworkPolicy(
        allowed_cidrs=(ipaddress.ip_network("127.0.0.1/32"),),
        allowed_domains=(domain,),
        denied_cidrs=(),
    )


@contextmanager
def running_local_sshd(
    tmp_path: Path,
    *,
    authorized_pub_keys: str | tuple[str, ...],
    subdir: str = "sshd",
    extra_config: str = "",
    skip_if_unstartable: bool = True,
) -> Iterator[tuple[int, str, str]]:
    """Start an unprivileged local ``sshd`` on 127.0.0.1 and yield ``(port, host_pub, current_user)``."""

    sshd_bin = sshd_binary()
    assert sshd_bin is not None
    sshd_dir = tmp_path / subdir
    sshd_dir.mkdir(mode=0o700, exist_ok=True)
    host_key_path, _, host_pub = generate_ed25519_keypair(sshd_dir, name="ssh_host_ed25519_key")
    host_key_path.chmod(0o600)
    keys = (authorized_pub_keys,) if isinstance(authorized_pub_keys, str) else authorized_pub_keys
    auth_keys = sshd_dir / "authorized_keys"
    auth_keys.write_text("\n".join(k.strip() for k in keys) + "\n", encoding="utf-8")
    auth_keys.chmod(0o600)
    port = free_tcp_port()
    user = current_unix_user()
    sshd_config = sshd_dir / "sshd_config"
    sshd_config.write_text(
        f"Port {port}\n"
        "ListenAddress 127.0.0.1\n"
        f"HostKey {host_key_path}\n"
        f"AuthorizedKeysFile {auth_keys}\n"
        "PasswordAuthentication no\n"
        "KbdInteractiveAuthentication no\n"
        "PubkeyAuthentication yes\n"
        "UsePAM no\n"
        "StrictModes no\n"
        f"PidFile {sshd_dir / 'sshd.pid'}\n"
        f"{extra_config}",
        encoding="utf-8",
    )
    sshd_proc = subprocess.Popen(
        [sshd_bin, "-D", "-e", "-f", str(sshd_config)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    try:
        ready = False
        for _ in range(50):
            if sshd_proc.poll() is not None:
                break
            try:
                with socket.create_connection(("127.0.0.1", port), timeout=0.1):
                    ready = True
                    break
            except OSError:
                time.sleep(0.05)
        if not ready:
            stderr_text = (sshd_proc.stderr.read() if sshd_proc.stderr else b"").decode("utf-8", errors="replace")
            if skip_if_unstartable:
                pytest.skip(f"Local unprivileged sshd could not bind/start in this environment: {stderr_text}")
            raise RuntimeError(f"Local sshd failed to start: {stderr_text}")
        yield port, host_pub, user
    finally:
        sshd_proc.terminate()
        try:
            sshd_proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            sshd_proc.kill()
            sshd_proc.wait(timeout=5)


# -- Fake SSH / keyscan / sudo / tailscale executables -------------------------


def write_fake_keyscan(directory: Path, *, public_key: str, host_label: str = "198.51.100.77") -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    script = directory / "fake-ssh-keyscan"
    script.write_text(f"#!/bin/sh\nprintf '{host_label} {public_key}\\n'\n", encoding="utf-8")
    script.chmod(0o755)
    return script


def write_fake_ssh_exec(
    directory: Path,
    *,
    mode: str = "exec",
    state_dir: Path | None = None,
    extract_root: Path | None = None,
) -> Path:
    """Create a fake ``ssh`` executable (modes: ``exec``, ``bootstrap``, ``tool``)."""

    directory.mkdir(parents=True, exist_ok=True)
    script = directory / f"fake-ssh-{mode}"
    state_root = str(state_dir or directory)
    if mode == "exec":
        script.write_text(
            f"#!{sys.executable}\n"
            "import os, subprocess, sys\n"
            "args = sys.argv[1:]\n"
            "idx = args.index('--')\n"
            "tail = args[idx + 1:]\n"
            "if len(tail) <= 1:\n"
            "    line = sys.stdin.readline()\n"
            "    sys.stdout.write('remote:' + line)\n"
            "    sys.stdout.flush()\n"
            "    import time; time.sleep(5)\n"
            "    sys.exit(0)\n"
            "cmd = ' '.join(tail[1:])\n"
            "env = dict(os.environ)\n"
            f"env['HOME'] = {state_root!r}\n"
            "res = subprocess.run(['sh', '-c', cmd], env=env, start_new_session=True)\n"
            "sys.exit(res.returncode)\n",
            encoding="utf-8",
        )
    elif mode == "bootstrap":
        script.write_text(
            f"#!{sys.executable}\n"
            "import os, pathlib, subprocess, sys\n"
            "args = sys.argv[1:]\n"
            f"home = pathlib.Path({state_root!r})\n"
            "home.mkdir(parents=True, exist_ok=True)\n"
            "idx = args.index('--')\n"
            "tail = args[idx + 1:]\n"
            "cmd = ' '.join(tail[1:]) if len(tail) > 1 else ''\n"
            "if 'PasswordAuthentication=yes' in args:\n"
            "    askpass = os.environ.get('SSH_ASKPASS')\n"
            "    if not askpass:\n"
            "        sys.stderr.write('missing SSH_ASKPASS\\n')\n"
            "        sys.exit(255)\n"
            "    pw = subprocess.run([askpass, 'password:'], capture_output=True, text=True).stdout.strip()\n"
            "    expected = (home / 'expected_password').read_text(encoding='utf-8').strip()\n"
            "    if pw != expected:\n"
            "        sys.stderr.write(f'Permission denied for password {pw}\\n')\n"
            "        sys.exit(255)\n"
            "    env = dict(os.environ)\n"
            "    env['HOME'] = str(home)\n"
            "    sys.exit(subprocess.run(['sh', '-c', cmd], env=env).returncode)\n"
            "auth_keys = home / '.ssh' / 'authorized_keys'\n"
            "if not auth_keys.is_file() or not auth_keys.read_text(encoding='utf-8').strip():\n"
            "    sys.stderr.write('Permission denied (publickey).\\n')\n"
            "    sys.exit(255)\n"
            "if not cmd:\n"
            "    line = sys.stdin.readline()\n"
            "    sys.stdout.write('opened:' + line)\n"
            "    sys.stdout.flush()\n"
            "    import time; time.sleep(5)\n"
            "    sys.exit(0)\n"
            "env = dict(os.environ)\n"
            "env['HOME'] = str(home)\n"
            "sys.exit(subprocess.run(['sh', '-c', cmd], env=env).returncode)\n",
            encoding="utf-8",
        )
    elif mode == "tool":
        ext_root = str(extract_root or (directory / "extract"))
        script.write_text(
            f"#!{sys.executable}\n"
            "import os, pathlib, subprocess, sys\n"
            f"extract_root = pathlib.Path({ext_root!r})\n"
            f"state_dir = pathlib.Path({state_root!r})\n"
            "state_dir.mkdir(parents=True, exist_ok=True)\n"
            "argv = sys.argv[1:]\n"
            "if '-tt' in argv:\n"
            "    line = sys.stdin.readline()\n"
            "    sys.stdout.write(f'pty:{line}')\n"
            "    sys.stdout.flush()\n"
            "    import time; time.sleep(10)\n"
            "    sys.exit(0)\n"
            "if '--' not in argv:\n"
            "    sys.exit(2)\n"
            "idx = argv.index('--')\n"
            "remote_cmd = ' '.join(argv[idx + 2:])\n"
            "if os.environ.get('SSH_ASKPASS') and 'authorized_keys' in remote_cmd:\n"
            "    pw = subprocess.check_output([os.environ['SSH_ASKPASS']], text=True).strip()\n"
            "    pub = sys.stdin.readline().strip()\n"
            "    (state_dir / 'askpass_pw.txt').write_text(pw, encoding='utf-8')\n"
            "    (state_dir / 'enrolled_pub.txt').write_text(pub, encoding='utf-8')\n"
            "    sys.exit(0)\n"
            "if 'tar -xzf -' in remote_cmd:\n"
            "    extract_root.mkdir(parents=True, exist_ok=True)\n"
            "    data = sys.stdin.buffer.read()\n"
            "    sys.exit(subprocess.run(['tar', '-xzf', '-', '-C', str(extract_root)], input=data).returncode)\n"
            "env = dict(os.environ)\n"
            "env['HOME'] = str(state_dir)\n"
            "sys.exit(subprocess.run(['sh', '-c', remote_cmd], stdin=sys.stdin, stdout=sys.stdout, stderr=sys.stderr, env=env).returncode)\n",
            encoding="utf-8",
        )
    else:
        raise ValueError(f"Unsupported fake ssh mode: {mode!r}")
    script.chmod(0o755)
    return script


def write_fake_sudo(
    directory: Path,
    *,
    behavior: str = "password",
    expected_password: str = "SuperAdminPass!99",
    calls_log: Path | None = None,
    isolate_child_session: bool = True,
) -> Path:
    """Create a realistic fake sudo binary matching -k, TS_PPID, and optional session isolation."""

    directory.mkdir(parents=True, exist_ok=True)
    stamp_dir = directory / f"sudo_stamps_{behavior}"
    stamp_dir.mkdir(parents=True, exist_ok=True)
    binary = directory / f"fake-sudo-{behavior}"
    calls_log_str = str(calls_log) if calls_log is not None else ""
    binary.write_text(
        f"#!{sys.executable}\n"
        "import json, os, pathlib, subprocess, sys\n"
        f"behavior = {behavior!r}\n"
        f"expected = {expected_password!r}\n"
        f"stamp_dir = pathlib.Path({str(stamp_dir)!r})\n"
        f"calls_log = pathlib.Path({calls_log_str!r}) if {bool(calls_log_str)!r} else None\n"
        f"isolate_session = {isolate_child_session!r}\n"
        "stamp = stamp_dir / f'ppid_{os.getppid()}'\n"
        "args = sys.argv[1:]\n"
        "if calls_log is not None:\n"
        "    with calls_log.open('a', encoding='utf-8') as fh:\n"
        "        fh.write(json.dumps(args) + '\\n')\n"
        "if args == ['-k']:\n"
        "    stamp.unlink(missing_ok=True)\n"
        "    sys.exit(0)\n"
        "if '-v' in args and '-S' in args:\n"
        "    pw = sys.stdin.readline().rstrip('\\r\\n')\n"
        "    if pw != expected:\n"
        "        sys.stderr.write('Sorry, try again.\\n')\n"
        "        sys.exit(1)\n"
        "    if behavior != 'no_timestamp' and '-k' not in args:\n"
        "        stamp.write_text('ok', encoding='utf-8')\n"
        "    sys.exit(0)\n"
        "if '-n' in args and 'true' in args and '--' not in args:\n"
        "    if behavior == 'nopasswd' or stamp.is_file():\n"
        "        sys.exit(0)\n"
        "    sys.stderr.write('sudo: a password is required\\n')\n"
        "    sys.exit(1)\n"
        "if '-n' in args and '--' in args:\n"
        "    if behavior != 'nopasswd' and not stamp.is_file():\n"
        "        sys.stderr.write('sudo: a password is required\\n')\n"
        "        sys.exit(1)\n"
        "    cmd = args[args.index('--') + 1:]\n"
        "    sys.exit(subprocess.run(cmd, start_new_session=isolate_session).returncode)\n"
        "sys.exit(2)\n",
        encoding="utf-8",
    )
    binary.chmod(0o755)
    return binary


def write_fake_tailscale(directory: Path, record_file: Path, *, output_mode: str = "connected") -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    binary = directory / "fake-tailscale"
    binary.write_text(
        f"#!{sys.executable}\n"
        "import json, pathlib, stat, sys\n"
        f"record = pathlib.Path({str(record_file)!r})\n"
        f"output_mode = {output_mode!r}\n"
        "args = sys.argv[1:]\n"
        "key_value = ''\n"
        "key_mode = None\n"
        "key_path = ''\n"
        "for item in args:\n"
        "    if item.startswith('--auth-key=file:'):\n"
        "        key_path = item.split('file:', 1)[1]\n"
        "        p = pathlib.Path(key_path)\n"
        "        key_mode = oct(stat.S_IMODE(p.lstat().st_mode))\n"
        "        key_value = p.read_text(encoding='utf-8').strip()\n"
        "record.write_text(json.dumps({'args': args, 'key_path': key_path, 'key_mode': key_mode, "
        "'key_value': key_value, 'auth_key': key_value}), encoding='utf-8')\n"
        "if output_mode == 'echo_key':\n"
        "    print(f'tailscale connected with {key_value}')\n"
        "else:\n"
        "    print('tailscale-connected')\n"
        "sys.exit(0)\n",
        encoding="utf-8",
    )
    binary.chmod(0o755)
    return binary


# -- Material providers, sessions, targets, catalog, and brokers ---------------


class MaterialProvider:
    def __init__(self, material: SSHCredentialMaterial):
        self.material = material

    @contextmanager
    def prepare(self, _session: InteractiveSessionV1) -> Iterator[SSHCredentialMaterial]:
        yield self.material


def write_material(tmp_path: Path, *, key_bytes: bytes) -> SSHCredentialMaterial:
    identity, known_hosts = write_ssh_material(tmp_path / "ssh", key_bytes=key_bytes)
    return SSHCredentialMaterial(identity_file=identity, known_hosts_file=known_hosts)


def make_basic_session(key_bytes: bytes, *, session_id: str = "ssh_sess_test") -> InteractiveSessionV1:
    target = SSHConnectionTargetV1(
        host="ops.internal",
        username="deploy",
        host_key_algorithm="ssh-ed25519",
        host_key_fingerprint=host_key_fingerprint(key_bytes),
        credential_binding_id="credential_binding_ssh",
    )
    digest = target.calculate_digest()
    return InteractiveSessionV1(
        session_id=session_id,
        owner=team_owner(),
        target=target,
        target_digest=digest,
        connect_activation=build_activation(
            ExecutionActivationKind.SSH_CONNECT,
            resource_id=session_id,
            resource_digest=digest,
            function="create_execution_ssh_session",
            expires_at=datetime.now(timezone.utc) + timedelta(hours=1),
        ),
    )


def make_typing_approval(session: InteractiveSessionV1) -> ActivationRecordV2:
    return build_activation(
        ExecutionActivationKind.SSH_INTERACT,
        resource_id=session.session_id,
        resource_digest=session.target_digest,
        function="change:execution_ssh_interaction",
    )


def make_basic_broker(
    tmp_path: Path,
    repository: SqliteExecutionControlRepository,
    *,
    key_bytes: bytes = b"test-host-public-key",
    material_provider: Any = None,
    broker_id: str = "ssh-broker-a",
    **extra: Any,
) -> SSHSessionBroker:
    return SSHSessionBroker(
        repository=repository,
        authorization_guard=AGREEMENT_GUARD,
        material_provider=material_provider or MaterialProvider(write_material(tmp_path, key_bytes=key_bytes)),
        artifact_store=FilesystemArtifactStore(tmp_path / "artifacts"),
        team_id="team_alpha",
        broker_id=broker_id,
        ssh_executable=str(fake_ssh(tmp_path / "bin")),
        **extra,
    )


def make_pinned_target_settings(
    target_id: str,
    host: str,
    fp: str,
    binding_id: str,
    identity: Path,
    known_hosts: Path,
    *,
    port: int = 22,
    username: str = "automation",
) -> ExecutionSSHTargetSettings:
    return ExecutionSSHTargetSettings(
        target_id=target_id,
        host=host,
        port=port,
        username=username,
        host_key_algorithm="ssh-ed25519",
        host_key_fingerprint=fp,
        credential_binding_id=binding_id,
        identity_file=str(identity),
        known_hosts_file=str(known_hosts),
    )


def make_enrolled_target(
    *,
    target_id: str,
    host: str,
    port: int,
    username: str,
    platform: SSHTargetPlatform,
    host_pub: str,
    credential_key: str,
    credential_pub: str | None = None,
    credential_pub_fp: str | None = None,
    bootstrap_credential_key: str | None = None,
    owner_scope: OwnerScopeV1 = USER_OWNER,
    lifecycle: SSHTargetLifecycle = SSHTargetLifecycle.TEMPORARY,
    expires_at: datetime | None = None,
    reason: str = "Test target enrollment",
    mode: Any = None,
    function: str = "change:execution_ssh_target_enroll",
) -> EnrolledSSHTargetV1:
    host_algo, host_fp = ssh_public_key_sha256_fingerprint(host_pub)
    if credential_pub_fp is not None:
        cred_fp = credential_pub_fp
    elif credential_pub is not None:
        _, cred_fp = ssh_public_key_sha256_fingerprint(credential_pub)
    else:
        cred_fp = host_fp
    effective_expires = (
        expires_at
        if expires_at is not None or lifecycle == SSHTargetLifecycle.PERSISTENT
        else datetime.now(timezone.utc) + timedelta(hours=2)
    )
    digest = enrolled_ssh_target_digest(
        target_id=target_id,
        owner=owner_scope,
        host=host,
        port=port,
        username=username,
        platform=platform,
        host_key_algorithm=host_algo,
        host_key_fingerprint=host_fp,
        host_key_public_key=host_pub,
        credential_key=credential_key,
        credential_owner_scope=owner_scope,
        credential_public_key_fingerprint=cred_fp,
        bootstrap_credential_key=bootstrap_credential_key,
        bootstrap_credential_owner_scope=owner_scope if bootstrap_credential_key else None,
        lifecycle=lifecycle,
        expires_at_utc=effective_expires,
        reason=reason,
    )
    act_kw: dict[str, Any] = {
        "resource_id": target_id,
        "resource_digest": digest,
        "owner_scope": owner_scope,
        "function": function,
        "expires_at": effective_expires,
    }
    if mode is not None:
        act_kw["mode"] = mode
    return EnrolledSSHTargetV1(
        target_id=target_id,
        owner=owner_scope,
        host=host,
        port=port,
        username=username,
        platform=platform,
        host_key_algorithm=host_algo,
        host_key_fingerprint=host_fp,
        host_key_public_key=host_pub,
        credential_key=credential_key,
        credential_owner_scope=owner_scope,
        credential_public_key_fingerprint=cred_fp,
        bootstrap_credential_key=bootstrap_credential_key,
        bootstrap_credential_owner_scope=owner_scope if bootstrap_credential_key else None,
        lifecycle=lifecycle,
        expires_at_utc=effective_expires,
        reason=reason,
        activation=build_activation(ExecutionActivationKind.SSH_TARGET_ENROLL, **act_kw),
    )


def create_session_and_delegation(
    repository: SqliteExecutionControlRepository,
    target: EnrolledSSHTargetV1,
    bounds: SSHDelegationBoundsV1 | None,
    *,
    session_id: str,
    expires_in_seconds: int = 600,
    owner_scope: OwnerScopeV1 = USER_OWNER,
    mode: Any = None,
) -> InteractiveSessionV1:
    conn_target = target.to_connection_target()
    conn_digest = conn_target.calculate_digest()
    act_extra: dict[str, Any] = {"mode": mode} if mode is not None else {}
    session = InteractiveSessionV1(
        session_id=session_id,
        owner=owner_scope,
        target=conn_target,
        target_digest=conn_digest,
        connect_activation=build_activation(
            ExecutionActivationKind.SSH_CONNECT,
            resource_id=session_id,
            resource_digest=conn_digest,
            owner_scope=owner_scope,
            function="create_execution_ssh_session",
            expires_at=datetime.now(timezone.utc) + timedelta(hours=1),
            **act_extra,
        ),
    )
    repository.create_interactive_session(session)
    if bounds is not None:
        interaction_act = build_activation(
            ExecutionActivationKind.SSH_INTERACT,
            resource_id=session_id,
            resource_digest=ssh_interaction_resource_digest(target_digest=conn_digest, bounds=bounds),
            owner_scope=owner_scope,
            function="change:execution_ssh_interaction",
            expires_at=datetime.now(timezone.utc) + timedelta(seconds=expires_in_seconds),
            **act_extra,
        )
        repository.put_ssh_interaction(interaction_act, bounds=bounds)
    return session


def make_catalog_broker(
    tmp_path: Path,
    repository: SqliteExecutionControlRepository,
    *,
    secrets_map: dict[tuple[str, str], str],
    ssh_executable: Path,
    network_policy: SSHNetworkPolicy | None = None,
    resolver: Any = None,
    local_address_checker: Any = None,
    allow_password_bootstrap: bool = False,
    sudo_search_paths: tuple[str, ...] | None = None,
    tailscale_search_paths: tuple[str, ...] | None = None,
    revocation_poll_interval_seconds: float = 0.05,
    broker_id: str = "ssh-broker-ops-test",
) -> SSHSessionBroker:
    catalog_provider = CatalogSSHCredentialMaterialProvider(
        ephemeral_base_dir=tmp_path / "ssh-ephemeral",
        secret_resolver=lambda key, field_name, _owner: secrets_map.get((key, field_name)),
    )
    composite = CompositeSSHCredentialMaterialProvider(
        configured_provider=ConfiguredSSHCredentialMaterialProvider({}),
        catalog_provider=catalog_provider,
    )
    kwargs: dict[str, Any] = {}
    if sudo_search_paths is not None:
        kwargs["sudo_search_paths"] = sudo_search_paths
    if tailscale_search_paths is not None:
        kwargs["tailscale_search_paths"] = tailscale_search_paths
    return SSHSessionBroker(
        repository=repository,
        authorization_guard=AGREEMENT_GUARD,
        material_provider=composite,
        artifact_store=FilesystemArtifactStore(tmp_path / "artifacts"),
        team_id="team_alpha",
        broker_id=broker_id,
        ssh_executable=str(ssh_executable),
        network_policy=network_policy or SSHNetworkPolicy.default(),
        resolver=resolver or (lambda host, _port: (host,)),
        local_address_checker=local_address_checker or (lambda _ip: False),
        allow_password_bootstrap=allow_password_bootstrap,
        revocation_poll_interval_seconds=revocation_poll_interval_seconds,
        **kwargs,
    )


def seed_ssh_catalog(
    db_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    owner_scope: Any,
    key_name: str = "build_mac_ssh_key",
    boot_name: str | None = "build_mac_ssh_bootstrap",
    pub_line: str | None = None,
    boot_username: str = "admin",
    include_tailscale_key: bool = True,
    key_display_name: str = "Build Mac SSH Key",
    key_purpose: str = "SSH key for build host",
    boot_display_name: str = "Build Mac Bootstrap",
    boot_purpose: str = "One-time bootstrap password",
    use_item_id: bool = False,
) -> str:
    monkeypatch.setenv("SECURE_TOOL_BROKER_CREDENTIAL_CATALOG_DB_PATH", str(db_path))
    key_pub = pub_line or framed_ed25519_pub(b"\x11" * 32)
    ref_key = "item_id" if use_item_id else "item_name"

    def _ref(name: str, field_ref: str) -> CatalogSourceRef:
        return CatalogSourceRef(source="sealbox", field_ref=field_ref, **{ref_key: name})

    creds: dict[str, CatalogCredential] = {
        key_name: CatalogCredential(
            display_name=key_display_name,
            purpose=key_purpose,
            fields={
                "ssh_public_key": CatalogCredentialField(
                    kind="custom", visibility="metadata_visible", value_source="user_provided", value=key_pub
                ),
                "ssh_private_key": CatalogCredentialField(
                    kind="credential_file",
                    visibility="secret",
                    value_source="existing_source",
                    resolution_order=[_ref(key_name, "ssh_private_key")],
                ),
            },
        )
    }
    if boot_name is not None:
        boot_fields: dict[str, CatalogCredentialField] = {
            "username": CatalogCredentialField(
                kind="username", visibility="metadata_visible", value_source="user_provided", value=boot_username
            ),
            "admin_password": CatalogCredentialField(
                kind="password",
                visibility="secret",
                value_source="existing_source",
                resolution_order=[_ref(boot_name, "admin_password")],
            ),
        }
        if include_tailscale_key:
            boot_fields["tailscale_auth_key"] = CatalogCredentialField(
                kind="token",
                visibility="secret",
                value_source="existing_source",
                resolution_order=[_ref(boot_name, "tailscale_auth_key")],
            )
        creds[boot_name] = CatalogCredential(
            display_name=boot_display_name, purpose=boot_purpose, fields=boot_fields
        )
    scope = (
        CredentialOwnerScope.user(owner_scope.owner_id)
        if owner_scope.scope_kind.value == "user"
        else CredentialOwnerScope.team(owner_scope.team_id)
    )
    credential_catalog.save_catalog(CredentialCatalog(credentials=creds), scope=scope)
    return key_pub


def make_worker_agent(lead: Any, *, agent_id: str, agent_type: str) -> Any:
    fields = dict(vars(lead))
    fields["id"] = agent_id
    fields["agent_id"] = agent_id
    fields["named_agent_type"] = agent_type
    fields["is_team_lead"] = False
    return SimpleNamespace(**fields)


@asynccontextmanager
async def running_ssh_broker(
    instance: Any,
    lead: Any,
    monkeypatch: pytest.MonkeyPatch,
    *,
    root_token: str = "test-ssh-broker-root",
    configure_runtime: Any = None,
) -> AsyncIterator[tuple[Any, Any, str]]:
    """Start a real ``SecureToolBrokerService`` for SSH tests and bind agent env vars to it."""

    from aiohttp.test_utils import TestServer
    from access_control.caller_tokens import CALLER_MANAGER, derive_caller_token
    from secure_tool_broker.access_gate import build_broker_access_gate
    from secure_tool_broker.execution_ssh import BrokerExecutionSSHConfig
    from secure_tool_broker.service import SecureToolBrokerService
    from tests.broker_access_support import broker_authority_verifier

    auth_enabled = bool(instance.config.authorization.enabled)
    gate = build_broker_access_gate(
        instance_root=instance.root,
        team_id=lead.team_id,
        authorization_enabled=auth_enabled,
        storage_settings=instance.config.manager_storage_settings,
        cedar_binary=str(CEDAR_BINARY) if auth_enabled else None,
        verifier=broker_authority_verifier(),
        lead_agent_type="TeamArchitect",
    )
    ssh_cfg = BrokerExecutionSSHConfig.from_runtime_settings(
        instance_root_path=str(instance.root),
        instance_name=instance.config.instance_name,
        storage_settings=instance.config.manager_storage_settings,
        ssh=instance.config.execution_control.ssh,
        execution_enabled=instance.config.execution_control.enabled,
        lead_agent_type="TeamArchitect",
        config_path=str(instance.config_path),
        config_source_revision=instance.config.source_revision,
    )
    broker_service = SecureToolBrokerService(token=root_token, access_gate=gate, execution_ssh_config=ssh_cfg)
    if configure_runtime is not None:
        assert broker_service._execution_ssh is not None
        configure_runtime(broker_service._execution_ssh)
    async with TestServer(broker_service.build_app()) as server:
        base_url = str(server.make_url("")).rstrip("/")
        monkeypatch.setenv("SECURE_TOOL_BROKER_INTERNAL_BASE_URL", base_url)
        monkeypatch.setenv("SECURE_TOOL_BROKER_TOKEN", derive_caller_token(root_token, CALLER_MANAGER))
        yield broker_service, server, root_token


def setup_cedar_ssh_e2e_world(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    key_name: str,
    boot_name: str,
    admin_password: str,
    tailscale_key: str,
    host_pub_seed: bytes = b"\x55" * 32,
    agent_types: dict[str, dict[str, Any]] | None = None,
    block_worker_type: str | None = None,
    key_display_name: str = "E2E SSH Key",
    key_purpose: str = "Deploy E2E host",
    boot_display_name: str = "E2E Host Bootstrap",
    boot_purpose: str = "Bootstrap admin account",
) -> SimpleNamespace:
    """Build the full real-Cedar SSH E2E fixture shared by tool and recipe-only tests."""

    from custom_tools._ports import AGENT_TYPE_SOURCE_PORT

    use_signed_contexts(monkeypatch)
    monkeypatch.setattr(
        AGENT_TYPE_SOURCE_PORT,
        "_impl",
        lambda: dict(agent_types or {"TeamArchitect": {}, "CodeWritingAgent": {}, "WebResearchAgent": {}}),
    )
    _, client_priv, client_pub = generate_ed25519_keypair(tmp_path / "keys", name="client_ed25519")
    _, client_pub_fp = ssh_public_key_sha256_fingerprint(client_pub)
    host_pub = framed_ed25519_pub(host_pub_seed)
    _, host_fp = ssh_public_key_sha256_fingerprint(host_pub)

    extract_root = tmp_path / "remote_extract"
    remote_state = tmp_path / "remote_state"
    fake_ssh_bin = write_fake_ssh_exec(
        tmp_path / "tool_bin", mode="tool", extract_root=extract_root, state_dir=remote_state
    )
    fake_keyscan_bin = write_fake_keyscan(tmp_path / "tool_bin", public_key=host_pub)
    fake_sudo_bin = write_fake_sudo(
        tmp_path / "tool_sudo", expected_password=admin_password, isolate_child_session=False
    )
    ts_record = tmp_path / "ts_record.json"
    fake_ts_bin = write_fake_tailscale(tmp_path / "tool_ts", ts_record)

    instance = execution_instance(tmp_path, authorization_enabled=True)
    instance.config.user.display_name = "Alice Smith"
    instance.config.execution_control.ssh.ssh_executable = str(fake_ssh_bin)
    instance.config.execution_control.ssh.allow_password_bootstrap = True
    instance.config.execution_control.ssh.max_delegation_ttl_seconds = 1800
    instance.config.save(instance.config_path)

    lead = execution_lead(instance)
    set_agent_ref(lead)
    access_svc = access_runtime.runtime_access(lead).service
    assert access_svc is not None
    access_svc.grant_by_person(
        owner(lead),
        GrantV1(
            grant_id="new",
            team_id=lead.team_id,
            subject=SubjectRefV1(kind=SubjectKind.AGENT_TYPE, id=f"{lead.team_id}/TeamArchitect"),
            target=TargetRefV1(kind=TargetKind.TOOL, id="fn:execution_control"),
            level=AccessLevel.WRITE,
            lifetime=GrantLifetime.UNTIL_REVOKED,
            delegation_depth=1,
            delegation_mode=DelegationMode.AUTOMATIC,
            for_person_id=owner(lead).person_id,
            granted_by=SubjectRefV1(kind=SubjectKind.USER, id=owner(lead).person_id),
            created_at_utc=datetime.now(timezone.utc),
        ),
    )
    if block_worker_type is not None:
        access_svc.grant_by_person(
            owner(lead),
            GrantV1(
                grant_id="new",
                team_id=lead.team_id,
                kind=GrantKind.BLOCK,
                subject=SubjectRefV1(kind=SubjectKind.AGENT_TYPE, id=f"{lead.team_id}/{block_worker_type}"),
                target=TargetRefV1(kind=TargetKind.TOOL, id="fn:execution_control"),
                level=AccessLevel.READ,
                lifetime=GrantLifetime.UNTIL_REVOKED,
                granted_by=SubjectRefV1(kind=SubjectKind.USER, id=owner(lead).person_id),
                created_at_utc=datetime.now(timezone.utc),
            ),
        )

    exec_service = ExecutionControlService(lead)
    held = fake_sealbox(monkeypatch)
    held[f"{key_name}:ssh_private_key"] = client_priv
    held[f"{boot_name}:admin_password"] = admin_password
    held[f"{boot_name}:tailscale_auth_key"] = tailscale_key
    seed_ssh_catalog(
        instance.config.credential_catalog_database_path,
        monkeypatch,
        owner_scope=exec_service.owner,
        key_name=key_name,
        boot_name=boot_name,
        pub_line=client_pub,
        boot_username="ops",
        key_display_name=key_display_name,
        key_purpose=key_purpose,
        boot_display_name=boot_display_name,
        boot_purpose=boot_purpose,
        use_item_id=True,
    )

    def _configure_e2e(rt: Any) -> None:
        rt.broker.ssh_keyscan_executable = str(fake_keyscan_bin)
        rt.broker.sudo_search_paths = (str(fake_sudo_bin),)
        rt.broker.tailscale_search_paths = (str(fake_ts_bin),)

    async def _invoke_with_access_hook(agent: Any, tool_fn: Any, **kwargs: Any) -> dict[str, Any]:
        set_agent_ref(agent)
        fn_name = tool_fn._tool_func.__name__
        decision = access_runtime.decide_call(agent, fn_name, kwargs)
        assert decision is not None
        if not decision.allowed:
            return {
                "status": "access_denied",
                "error_code": "hook_access_denied",
                "reason": decision.reason,
            }
        raw = tool_fn._tool_func(**kwargs)
        if hasattr(raw, "__await__"):
            raw = await raw
        return json.loads(raw) if isinstance(raw, str) else raw

    return SimpleNamespace(
        instance=instance,
        lead=lead,
        access_svc=access_svc,
        exec_service=exec_service,
        held=held,
        client_priv=client_priv,
        client_pub=client_pub,
        client_pub_fp=client_pub_fp,
        host_pub=host_pub,
        host_fp=host_fp,
        extract_root=extract_root,
        remote_state=remote_state,
        ts_record=ts_record,
        fake_ssh_bin=fake_ssh_bin,
        fake_keyscan_bin=fake_keyscan_bin,
        fake_sudo_bin=fake_sudo_bin,
        fake_ts_bin=fake_ts_bin,
        configure_e2e=_configure_e2e,
        invoke_with_access_hook=_invoke_with_access_hook,
    )
