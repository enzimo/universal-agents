#!/usr/bin/env python3
"""Start the standalone bundled runtime with local NATS/JetStream and optional Postgres."""

# ruff: noqa: E402

from __future__ import annotations

import argparse
import base64
from dataclasses import dataclass
import functools
import hashlib
import hmac
import logging
import os
from pathlib import Path
import secrets
import shlex
import shutil
import signal
import subprocess
import sys
import time
from typing import Callable, Mapping, Sequence
from urllib.parse import unquote, urlsplit

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from runtime_settings.instance_config import GatewayInstanceConfig, InstanceConfigFileError
from default_values import TRANSPORT_DEFAULTS
from docker.nats_service import (
    apply_local_nats_env,
    drop_supplied_bundled_store_dir,
    start_local_nats,
)
from ua_kernel.nats_service_config import (
    local_nats_enabled_from_env,
    local_nats_url,
)
from docker.launch_headless import (
    RuntimeLayoutError,
    build_process_env,
    ensure_instance_config_ready_for_headless_launch,
    load_env_file_values,
    resolve_env_file_path,
    terminate_process,
    use_process_timezone,
    validate_runtime_layout,
)
from env_secrets import PROCESS_POSTGRES, environment_for, materialize_secret_file_envs
from instance_upgrades.registry import default_upgrade_registry
from runtime_settings.transport import (
    precheck_launch_nats_policy,
    reject_plaintext_remote_nats_env_vars,
    reject_removed_nats_auth_env_vars,
)
from ua_kernel.atomic_io import atomic_write_bytes
from ua_kernel.nats_endpoints import validate_nats_endpoints_tls_policy
from ua_kernel.ports.upgrades import UpgradePhase, UpgradeStepContext
from storage.postgres_connection import (
    BUNDLED_POSTGRES_ADDRESS_ENV,
    postgres_dsn_at,
    redact_postgres_dsn,
)


LOGGER = logging.getLogger("docker.run_bundle")
INTERNAL_POSTGRES_HOST = "127.0.0.1"
INTERNAL_POSTGRES_PORT = 5432
POSTGRES_USER = "postgres"
POSTGRES_PM_STATUS_LINE_INDEX = 7
POSTGRES_PM_STATUS_READY = "ready"
# How the bundled PostgreSQL checks who logs in (its pg_hba.conf). Every login
# needs a password, over loopback TCP and over the local socket alike. Commands
# that agents run are held in a Landlock sandbox that limits files and TCP but
# not connections to a local socket, and they run as the runtime's own user
# (root in the container), so "trust" let any of them in as the administrator,
# and "peer" would too, since root can become the ``postgres`` user. Internal
# services must ask for credentials that sandboxed code cannot read (AGENTS.md,
# "Core invariants").
POSTGRES_PASSWORD_LOGIN = "scram-sha-256"
# A new data folder refuses every login until the rules below are written, so
# no start ever leaves a password-free rules file on disk.
POSTGRES_NO_LOGIN = "reject"
# Login methods that ask for no password, as an earlier release's rules file names them.
POSTGRES_PASSWORD_FREE_LOGINS = frozenset({"trust", "peer", "ident"})
POSTGRES_LOGIN_RULES_FILENAME = "pg_hba.conf"
POSTGRES_LOGIN_RULES = (
    "# Written by the Universal Agents bundle on every start (docker/run_bundle.py);\n"
    "# edits are replaced. Every login needs a password.\n"
    + "".join(
        f"{kind:<7} {database:<15} all             {address:<23} {POSTGRES_PASSWORD_LOGIN}\n"
        for database in ("all", "replication")
        for kind, address in (("local", ""), ("host", "127.0.0.1/32"), ("host", "::1/128"))
    )
)
POSTGRES_SCRAM_ITERATIONS = 4096
POSTGRES_SCRAM_SALT_BYTES = 16
# What the password check below answers when the administrator's password is
# the one just set. Kept in two parts so the statement sent to the server never
# holds the whole answer.
POSTGRES_ADMIN_PASSWORD_SET_PARTS = ("ua_bundle_admin_", "password_set")
# Shutdown timeout budget matched to Docker's 35s stop grace (docker-compose.yml
# stop_grace_period and install.sh --stop-timeout): 1s poll lag + 25s headless +
# 4s NATS + 4s Postgres = 34s <= 35s, giving team-services time to release its
# lease before NATS and Postgres stop.
BUNDLE_STOP_GRACE_SECONDS = 35
BUNDLE_HEADLESS_SHUTDOWN_TIMEOUT_SECONDS = 25.0
BUNDLE_NATS_SHUTDOWN_TIMEOUT_SECONDS = 4.0
BUNDLE_POSTGRES_SHUTDOWN_TIMEOUT_SECONDS = 4.0


@dataclass(frozen=True)
class BundlePostgresTarget:
    dsn: str
    database_name: str
    username: str
    password: str | None


@dataclass(frozen=True)
class BundlePaths:
    service_root: Path
    postgres_root: Path
    postgres_data: Path
    nats_root: Path
    nats_data: Path
    nats_logs: Path


def _bundle_paths() -> BundlePaths:
    service_root = Path(os.getenv("TEAM_BUNDLE_SERVICE_ROOT", "/data/services")).expanduser().resolve()
    postgres_root = service_root / "postgres"
    nats_root = service_root / "nats"
    return BundlePaths(
        service_root=service_root,
        postgres_root=postgres_root,
        postgres_data=postgres_root / "data",
        nats_root=nats_root,
        nats_data=nats_root / "data",
        nats_logs=nats_root / "log",
    )


# Earlier releases ran every process from a copy of instance_config.yaml written
# here at container start. Settings saved while the runtime ran went to the
# saved file, so the copy went stale until the container restarted. Nothing
# reads or writes it any more (owner's decision 2026-09-29).
REMOVED_RUNTIME_CONFIG_COPY = Path("runtime") / "instance_config.bundle.yaml"


def report_removed_runtime_config_copy(service_root: Path) -> None:
    """Tell the operator once per start that an old copy is ignored and may be deleted."""

    old_copy = service_root / REMOVED_RUNTIME_CONFIG_COPY
    if old_copy.exists():
        LOGGER.warning(
            "%s is no longer used: every process reads the saved instance_config.yaml and the "
            "bundle's own NATS and PostgreSQL details are applied in memory. Delete the file; "
            "hand edits in it never reached the saved settings. "
            "event=bundle_runtime_config_copy_ignored path=%s",
            old_copy,
            old_copy,
        )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Launch bundled or external messaging, optional Postgres, manager, and gateway for an onboarded instance."
        ),
    )
    parser.add_argument("--config", required=True, help="Path to the onboarded instance_config.yaml")
    parser.add_argument(
        "--env",
        default=None,
        help="Optional env file to merge before launch. Overrides config.launch.env_file_path.",
    )
    parser.add_argument(
        "--refresh-external-skills",
        action="store_true",
        help="Refresh configured external skill repositories before any agents start.",
    )
    parser.add_argument(
        "--skills-repository",
        action="append",
        default=None,
        help=(
            "Public GitHub repository containing a skills/ directory at any depth. Repeat to override "
            "workspace.external_skill_repositories for this launch."
        ),
    )
    parser.add_argument(
        "gateway_args",
        nargs=argparse.REMAINDER,
        help="Additional arguments forwarded to assistant_cli.py run-gateway",
    )
    return parser


def normalize_postgres_dsn_for_bundle(
    raw_dsn: str,
    *,
    host: str = INTERNAL_POSTGRES_HOST,
    port: int = INTERNAL_POSTGRES_PORT,
) -> str:
    return postgres_dsn_at(raw_dsn, host=host, port=port)


def _bundle_postgres_target(raw_dsn: str) -> BundlePostgresTarget:
    normalized = normalize_postgres_dsn_for_bundle(raw_dsn)
    parts = urlsplit(normalized)
    db_name = parts.path.lstrip("/")
    username = unquote(parts.username or "").strip()
    password = unquote(parts.password or "") if parts.password is not None else None
    if not username:
        raise ValueError(f"Bundle Postgres DSN must include a username: {redact_postgres_dsn(normalized)}")
    if not db_name:
        raise ValueError(f"Bundle Postgres DSN must include a database name: {redact_postgres_dsn(normalized)}")
    return BundlePostgresTarget(
        dsn=normalized,
        database_name=db_name,
        username=username,
        password=password,
    )


def collect_bundle_postgres_targets(
    config: GatewayInstanceConfig,
    *,
    env: Mapping[str, str],
) -> list[BundlePostgresTarget]:
    targets: list[BundlePostgresTarget] = []
    seen: set[str] = set()
    for settings in (
        config.resolve_manager_storage_settings(env=env),
        config.resolve_state_storage_settings(env=env),
    ):
        if settings.backend != "postgres" or not settings.postgres_dsn:
            continue
        target = _bundle_postgres_target(settings.postgres_dsn)
        if target.dsn in seen:
            continue
        seen.add(target.dsn)
        targets.append(target)
    return targets


def bundle_nats_servers(
    config: GatewayInstanceConfig,
    *,
    env: Mapping[str, str],
    bundled_nats_enabled: bool = True,
) -> list[str]:
    """The NATS servers every process uses: the bundle's own, or the operator's external ones."""

    configured = str(env.get("NATS_SERVERS") or "").strip()
    original_servers = (
        [item.strip() for item in configured.split(",") if item.strip()]
        if configured
        else list(config.transport.nats_servers or [])
    )
    original_url = str(
        env.get("NATS_URL") or config.transport.nats_url or TRANSPORT_DEFAULTS.nats_url.value
    ).strip()
    if bundled_nats_enabled:
        if original_servers and original_servers != [local_nats_url()]:
            LOGGER.warning(
                "Bundle runtime normalized NATS servers from %s to %s.",
                original_servers,
                [local_nats_url()],
            )
        elif original_url and original_url != local_nats_url():
            LOGGER.warning("Bundle runtime normalized NATS URL from %s to %s.", original_url, local_nats_url())
        return [local_nats_url()]
    servers = original_servers or [original_url or TRANSPORT_DEFAULTS.nats_url.value]
    if any("127.0.0.1" in server or "localhost" in server for server in servers):
        LOGGER.warning(
            "Local NATS is disabled but the effective NATS endpoint is local (%s). "
            "Ensure an external NATS server is reachable from inside the container or set NATS_SERVERS/NATS_URL.",
            servers,
        )
    LOGGER.info("Bundle runtime is using external NATS endpoint(s) %s.", servers)
    return servers


def _voice_summary(config: GatewayInstanceConfig) -> str:
    return (
        f"enabled={config.voice.enabled} input_enabled={config.voice.input_enabled} "
        f"output_enabled={config.voice.output_enabled} provider={config.voice.provider}"
    )


def _first_value(*values: str | None) -> str:
    return next((str(value).strip() for value in values if str(value or "").strip()), "")


def _bundle_postgres_env(
    config: GatewayInstanceConfig, env: dict[str, str], base_env: Mapping[str, str]
) -> None:
    """Point every process at the bundle's own PostgreSQL, when the settings use PostgreSQL.

    The address travels as ``BUNDLED_POSTGRES_ADDRESS_ENV`` (no secret), which
    the storage resolvers apply in memory to the saved connection strings.
    ``POSTGRES_DSN`` carries the same connection for code that reads it
    directly; ``POSTGRES_DSN_FILE`` is dropped, or the launcher would read the
    operator's original address back from the file (a secret file wins over
    a direct value, env_secrets).
    """

    env.pop("POSTGRES_DSN_FILE", None)
    env.pop(BUNDLED_POSTGRES_ADDRESS_ENV, None)
    if not collect_bundle_postgres_targets(config, env=base_env):
        env.pop("POSTGRES_DSN", None)
        return
    resolving = {**base_env, BUNDLED_POSTGRES_ADDRESS_ENV: f"{INTERNAL_POSTGRES_HOST}:{INTERNAL_POSTGRES_PORT}"}
    manager = config.resolve_manager_storage_settings(env=resolving)
    state = config.resolve_state_storage_settings(env=resolving)
    env[BUNDLED_POSTGRES_ADDRESS_ENV] = resolving[BUNDLED_POSTGRES_ADDRESS_ENV]
    env["POSTGRES_DSN"] = str(
        manager.postgres_dsn if manager.backend == "postgres" else state.postgres_dsn
    )


def build_bundle_runtime_env(
    config: GatewayInstanceConfig,
    *,
    base_env: Mapping[str, str],
    ambient_env: Mapping[str, str] | None = None,
    bundled_nats_enabled: bool = True,
) -> dict[str, str]:
    """The launcher's environment: the container's own plus the bundle's services.

    ``base_env`` is this process's full view (``build_process_env``) and
    decides the bundle's NATS and PostgreSQL details; they are added to
    ``ambient_env``, the environment the container started with. The launcher
    derives every other variable from the saved instance_config.yaml itself,
    so those stay settings it can recompute on an in-app restart
    (``docker.settings_environment``); copying them here would freeze them.
    Every process applies the bundle's details in memory
    (``runtime_settings.deployment_environment``); no file is written.
    A bundled store folder the container supplied is dropped: only this
    bundle's own start of the server sets it (``start_local_nats``).
    """

    env = dict(base_env if ambient_env is None else ambient_env)
    drop_supplied_bundled_store_dir(env, source="the container's environment", logger=LOGGER)
    servers = bundle_nats_servers(config, env=base_env, bundled_nats_enabled=bundled_nats_enabled)
    validate_nats_endpoints_tls_policy(servers, setting_name="NATS_SERVERS")
    env["TRANSPORT_TYPE"] = TRANSPORT_DEFAULTS.type.value
    env["NATS_URL"] = servers[0]
    env["NATS_SERVERS"] = ",".join(servers)
    if bundled_nats_enabled:
        env["NATS_JETSTREAM_ENABLED"] = "true"
    reject_removed_nats_auth_env_vars(base_env)
    reject_removed_nats_auth_env_vars(env)
    reject_plaintext_remote_nats_env_vars(env)
    _bundle_postgres_env(config, env, base_env)
    return env


def _ensure_directory(path: Path, *, owner: str | None = None) -> None:
    path.mkdir(parents=True, exist_ok=True)
    if owner:
        shutil.chown(path, user=owner, group=owner)


def _ensure_tree_owner(path: Path, *, owner: str) -> None:
    if not path.exists():
        return
    shutil.chown(path, user=owner, group=owner)
    for current_root, dirnames, filenames in os.walk(path):
        current = Path(current_root)
        shutil.chown(current, user=owner, group=owner)
        for name in dirnames:
            shutil.chown(current / name, user=owner, group=owner)
        for name in filenames:
            try:
                shutil.chown(current / name, user=owner, group=owner)
            except FileNotFoundError:
                continue


def _resolve_postgres_binary(name: str) -> str:
    resolved = shutil.which(name)
    if resolved:
        return resolved
    candidates = sorted(Path("/usr/lib/postgresql").glob(f"*/bin/{name}"), reverse=True)
    if candidates:
        return str(candidates[0])
    raise FileNotFoundError(f"Unable to locate PostgreSQL binary: {name}")


def _postgres_environment() -> dict[str, str]:
    """Bundled Postgres and its tools receive none of the runtime's secrets.

    This launcher's own environment holds every secret (it starts the
    headless supervisor with them); docker/secret_env_vars.yaml names no
    secret for the ``postgres`` process.
    """

    return environment_for(PROCESS_POSTGRES, os.environ)


def _run_as_user(
    user: str,
    command: Sequence[str],
    *,
    env: Mapping[str, str] | None = None,
    capture_output: bool = True,
    input_text: str | None = None,
) -> subprocess.CompletedProcess[str]:
    """Run ``command`` as ``user``; ``input_text`` is what it reads, so no secret is on a command line."""

    shell_command = " ".join(shlex.quote(part) for part in command)
    return subprocess.run(
        ["su", "-s", "/bin/sh", user, "-c", shell_command],
        check=False,
        cwd=REPO_ROOT,
        env=dict(env) if env is not None else _postgres_environment(),
        capture_output=capture_output,
        text=True,
        input=input_text,
    )


def _run_checked_as_user(
    user: str,
    command: Sequence[str],
    *,
    env: Mapping[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    result = _run_as_user(user, command, env=env)
    if result.returncode == 0:
        return result
    output = "\n".join(part for part in (result.stdout.strip(), result.stderr.strip()) if part).strip()
    rendered = f"\n{output}" if output else ""
    raise RuntimeError(f"Command failed for user {user}: {' '.join(command)}{rendered}")


def _wait_for_ready(
    label: str,
    command: Sequence[str],
    *,
    env: Mapping[str, str] | None = None,
    user: str | None = None,
    process: subprocess.Popen[bytes] | None = None,
    diagnostics: Callable[[], str] | None = None,
    timeout_seconds: float = 60.0,
) -> None:
    deadline = time.time() + timeout_seconds
    next_log_at = time.time() + 10.0
    last_output = ""
    while time.time() < deadline:
        if process is not None:
            code = process.poll()
            if code is not None:
                suffix = f"\n{last_output}" if last_output else ""
                diagnostic_text = diagnostics() if diagnostics is not None else ""
                if diagnostic_text:
                    suffix = f"{suffix}\n{diagnostic_text}"
                raise RuntimeError(f"{label} process exited before becoming ready with code {code}.{suffix}")
        if user:
            result = _run_as_user(user, command, env=env)
        else:
            result = subprocess.run(
                list(command),
                check=False,
                cwd=REPO_ROOT,
                env=dict(env) if env is not None else _postgres_environment(),
                capture_output=True,
                text=True,
            )
        if result.returncode == 0:
            return
        last_output = "\n".join(part for part in (result.stdout.strip(), result.stderr.strip()) if part).strip()
        if time.time() >= next_log_at:
            LOGGER.info("Still waiting for %s to become ready.", label)
            next_log_at = time.time() + 10.0
        time.sleep(1.0)
    suffix = f"\n{last_output}" if last_output else ""
    diagnostic_text = diagnostics() if diagnostics is not None else ""
    if diagnostic_text:
        suffix = f"{suffix}\n{diagnostic_text}"
    raise RuntimeError(f"Timed out waiting for {label} to become ready.{suffix}")


@functools.lru_cache(maxsize=1)
def _admin_password() -> str:
    """The bundled PostgreSQL administrator's password for this start.

    New on every start and held only in this launcher's memory: the launcher
    is the administrator's only user (it creates the team's user and database),
    so nothing is stored that sandboxed code or a backup could read. The
    database keeps only what checks the password (``set_postgres_admin_password``).
    """

    return secrets.token_urlsafe(32)


def _scram_sha_256_verifier(password: str) -> str:
    """What PostgreSQL stores to check ``password`` (RFC 5803), which is not enough to log in.

    PostgreSQL stores a value of this form as given, so the password itself is
    never sent to the server and cannot reach its log.
    """

    salt = secrets.token_bytes(POSTGRES_SCRAM_SALT_BYTES)
    salted = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, POSTGRES_SCRAM_ITERATIONS)
    stored_key = hashlib.sha256(hmac.digest(salted, b"Client Key", "sha256")).digest()
    server_key = hmac.digest(salted, b"Server Key", "sha256")
    encoded_salt, encoded_stored, encoded_server = (
        base64.b64encode(value).decode("ascii") for value in (salt, stored_key, server_key)
    )
    return f"SCRAM-SHA-256${POSTGRES_SCRAM_ITERATIONS}:{encoded_salt}${encoded_stored}:{encoded_server}"


def _allowed_password_free_logins(rules: bytes) -> bool:
    """Whether a login rules file lets anyone in without a password ("trust", or by operating-system user)."""

    return any(
        POSTGRES_PASSWORD_FREE_LOGINS & set(line.split())
        for line in rules.decode("utf-8", errors="replace").splitlines()
        if not line.lstrip().startswith("#")
    )


def write_postgres_login_rules(data_dir: Path, *, new_database: bool = False) -> None:
    """Make the data folder's login rules the bundle's own: every login needs a password.

    Runs on every start while the server is stopped, so a database an earlier
    release created with password-free logins is closed on its first start
    with this one, and a hand edit never reopens it. Replacing the rules of a
    database that existed before this start is logged; a ``new_database``
    only had the rules it was created with, which let nobody in.
    """

    rules_path = data_dir / POSTGRES_LOGIN_RULES_FILENAME
    wanted = POSTGRES_LOGIN_RULES.encode("utf-8")
    try:
        current: bytes | None = rules_path.read_bytes()
    except FileNotFoundError:
        current = None
    if current != wanted:
        atomic_write_bytes(rules_path, wanted)
        if current is not None and not new_database:
            LOGGER.warning(
                "The bundled PostgreSQL's login rules were replaced with the bundle's own, which ask "
                "every login for a password. event=bundled_postgres_login_rules_replaced path=%s "
                "password_free_before=%s",
                rules_path,
                str(_allowed_password_free_logins(current)).lower(),
            )
    os.chmod(rules_path, 0o600)
    shutil.chown(rules_path, user=POSTGRES_USER, group=POSTGRES_USER)


def set_postgres_admin_password(data_dir: Path) -> None:
    """Give the bundled administrator this start's password while the server is stopped.

    PostgreSQL's single-user mode asks for no login and opens no socket, so
    this also works on a database whose administrator never had a password or
    has one from an earlier start. The statements travel on standard input.
    Single-user mode exits with 0 after a failed statement, so the second
    statement reads the stored value back and only its answer counts as success.
    """

    verifier = _scram_sha_256_verifier(_admin_password())
    first_part, second_part = POSTGRES_ADMIN_PASSWORD_SET_PARTS
    statements = (
        f"ALTER ROLE \"{POSTGRES_USER}\" WITH LOGIN PASSWORD '{verifier}'\n"
        f"SELECT '{first_part}' || '{second_part}' AS outcome FROM pg_authid "
        f"WHERE rolname = '{POSTGRES_USER}' AND rolpassword = '{verifier}'\n"
    )
    result = _run_as_user(
        POSTGRES_USER,
        [_resolve_postgres_binary("postgres"), "--single", "-D", str(data_dir), "postgres"],
        input_text=statements,
    )
    if result.returncode == 0 and f"{first_part}{second_part}" in (result.stdout or ""):
        return
    output = "\n".join(part.strip() for part in (result.stdout or "", result.stderr or "") if part.strip())
    rendered = f"\n{output.replace(verifier, '<hidden>')}" if output else ""
    raise RuntimeError(
        "The bundled PostgreSQL could not set its administrator's password before starting, so the "
        "database was not started and nothing else in its data folder was changed. What PostgreSQL "
        f"said follows. event=bundled_postgres_admin_password_failed exit_code={result.returncode}{rendered}"
    )


def passwordless_login_refusal(targets: Sequence[BundlePostgresTarget]) -> str | None:
    """Why the bundle cannot serve these connection strings, or None when it can.

    The bundled PostgreSQL asks every login for a password, so a connection
    string without one can no longer log in. Earlier releases accepted it.
    """

    users = sorted({target.username for target in targets if not target.password})
    if not users:
        return None
    return (
        "The bundled PostgreSQL now asks every login for a password, because a login without one "
        "was open to any command an agent runs. The team's PostgreSQL connection string "
        f"(POSTGRES_DSN) names the user {', '.join(repr(user) for user in users)} without a password. "
        "Add one (postgresql://<user>:<password>@127.0.0.1:5432/<database>) and start again; the "
        "bundle sets that password on the user when it starts. "
        f"event=bundled_postgres_password_required users={','.join(users)}"
    )


def initialize_postgres_data_dir() -> None:
    """Make the data folder ready to start: created when empty, administrator password set, password-only logins.

    The password comes first. PostgreSQL refuses that step for a data folder
    it cannot open (one an older major version made, which the migration
    script still has to read with that version's own login rules), and the
    folder's rules are then left as they are.
    """

    paths = _bundle_paths()
    _ensure_directory(paths.postgres_root)
    _ensure_directory(paths.postgres_data)
    _ensure_tree_owner(paths.postgres_root, owner=POSTGRES_USER)
    new_database = not any(paths.postgres_data.iterdir())
    if new_database:
        initdb = _resolve_postgres_binary("initdb")
        _run_checked_as_user(
            POSTGRES_USER,
            [
                initdb,
                "-D",
                str(paths.postgres_data),
                "--username",
                POSTGRES_USER,
                "--auth-local",
                POSTGRES_NO_LOGIN,
                "--auth-host",
                POSTGRES_NO_LOGIN,
            ],
        )
    set_postgres_admin_password(paths.postgres_data)
    write_postgres_login_rules(paths.postgres_data, new_database=new_database)


def _read_postgres_pm_status(data_dir: Path) -> str | None:
    try:
        lines = (data_dir / "postmaster.pid").read_text(encoding="utf-8", errors="replace").splitlines()
    except FileNotFoundError:
        return None
    except OSError as exc:
        return f"unreadable: {exc}"
    if len(lines) <= POSTGRES_PM_STATUS_LINE_INDEX:
        return None
    return lines[POSTGRES_PM_STATUS_LINE_INDEX].strip() or None


def _wait_for_postgres_pm_ready(
    *,
    process: subprocess.Popen[bytes],
    data_dir: Path,
    timeout_seconds: float = 90.0,
) -> None:
    deadline = time.time() + timeout_seconds
    next_log_at = time.time() + 10.0
    last_status = "postmaster.pid is not present yet"
    while time.time() < deadline:
        code = process.poll()
        if code is not None:
            raise RuntimeError(
                "Postgres process exited before postmaster reported ready "
                f"with code {code}; last postmaster status: {last_status}"
            )
        status = _read_postgres_pm_status(data_dir)
        if status == POSTGRES_PM_STATUS_READY:
            return
        if status:
            last_status = status
        if time.time() >= next_log_at:
            LOGGER.info("Still waiting for Postgres postmaster readiness; status=%s.", last_status)
            next_log_at = time.time() + 10.0
        time.sleep(1.0)
    raise RuntimeError(f"Timed out waiting for Postgres postmaster readiness; last status: {last_status}")


def _admin_dsn(database: str) -> str:
    """The bundled PostgreSQL's administrator on ``database``.

    Holds no password: each connection passes ``_admin_password()`` separately,
    so this address is safe to log.
    """

    return f"postgresql://{POSTGRES_USER}@{INTERNAL_POSTGRES_HOST}:{INTERNAL_POSTGRES_PORT}/{database}"


def prepare_bundle_config(
    config: GatewayInstanceConfig,
    runtime_env: Mapping[str, str],
    *,
    env_path: Path | None = None,
) -> str | None:
    """Verify no unfinished team import blocks startup, run EARLY_PREFLIGHT steps, and upgrade the config file."""

    from team_transfer.runtime_guard import IMPORT_UNFINISHED_EVENT, require_finished_import
    from ua_kernel.transfer.errors import TransferError

    try:
        require_finished_import(config.layout)
    except TransferError as exc:
        return f"event={IMPORT_UNFINISHED_EVENT} {exc}"

    upgrade_registry = default_upgrade_registry()
    early_context = UpgradeStepContext(
        config=config,
        config_path=config.config_path,
        env_path=env_path,
        inherited_env=dict(runtime_env),
        logger=LOGGER,
    )
    try:
        for upgrade_step in upgrade_registry.steps_for_phase(UpgradePhase.EARLY_PREFLIGHT):
            step_result = upgrade_step.run(early_context)
            if step_result.refusal:
                return step_result.refusal
        ensure_instance_config_ready_for_headless_launch(config.config_path)
    except (InstanceConfigFileError, ValueError) as exc:
        return str(exc)
    finally:
        from storage.postgres_connection import close_postgres_pools

        close_postgres_pools()
    return None


def seed_postgres_from_targets(targets: Sequence[BundlePostgresTarget]) -> None:
    if not targets:
        LOGGER.info("Bundle runtime has no Postgres storage targets; skipping Postgres database seeding.")
        return
    try:
        import psycopg
        from psycopg import sql
    except ImportError as exc:  # pragma: no cover - dependency is expected in normal runtime
        raise RuntimeError("psycopg is required to seed bundled Postgres.") from exc

    refusal = passwordless_login_refusal(targets)
    if refusal:
        raise RuntimeError(refusal)
    admin_dsn = _admin_dsn("postgres")
    admin_password = _admin_password()
    with psycopg.connect(admin_dsn, autocommit=True, password=admin_password) as conn:
        with conn.cursor() as cur:
            for target in targets:
                cur.execute("SELECT 1 FROM pg_roles WHERE rolname = %s", (target.username,))
                if cur.fetchone() is None:
                    cur.execute(
                        sql.SQL("CREATE ROLE {} LOGIN PASSWORD {}").format(
                            sql.Identifier(target.username),
                            sql.Literal(target.password),
                        )
                    )
                else:
                    cur.execute(
                        sql.SQL("ALTER ROLE {} WITH LOGIN PASSWORD {}").format(
                            sql.Identifier(target.username),
                            sql.Literal(target.password),
                        )
                    )
                    if target.username == POSTGRES_USER and target.password:
                        # The team's own connection string names the administrator, so its
                        # password is the administrator's for every later connection here.
                        admin_password = target.password
                cur.execute("SELECT 1 FROM pg_database WHERE datname = %s", (target.database_name,))
                if cur.fetchone() is None:
                    cur.execute(
                        sql.SQL("CREATE DATABASE {} OWNER {}").format(
                            sql.Identifier(target.database_name),
                            sql.Identifier(target.username),
                        )
                    )
                LOGGER.info("Ensuring pgvector extension in %s", redact_postgres_dsn(target.dsn))
                admin_target_dsn = _admin_dsn(target.database_name)
                with psycopg.connect(
                    admin_target_dsn, autocommit=True, password=admin_password
                ) as target_conn:
                    with target_conn.cursor() as target_cur:
                        target_cur.execute("CREATE EXTENSION IF NOT EXISTS vector")
    for target in targets:
        LOGGER.info("Verified bundled Postgres target %s", redact_postgres_dsn(target.dsn))
        with psycopg.connect(target.dsn, autocommit=True) as verify_conn:
            with verify_conn.cursor() as verify_cur:
                verify_cur.execute("SELECT 1")


def start_postgres() -> subprocess.Popen[bytes]:
    initialize_postgres_data_dir()
    paths = _bundle_paths()
    postgres = _resolve_postgres_binary("postgres")
    command = [
        "su",
        "-s",
        "/bin/sh",
        POSTGRES_USER,
        "-c",
        "exec "
        + " ".join(
            shlex.quote(part)
            for part in (
                postgres,
                "-D",
                str(paths.postgres_data),
                "-h",
                INTERNAL_POSTGRES_HOST,
                "-p",
                str(INTERNAL_POSTGRES_PORT),
                "-k",
                "/tmp",
                "-c",
                "max_connections=200",
                # Set here so a setting saved in the data folder cannot point the
                # server at other login rules or store a password it cannot check.
                "-c",
                f"hba_file={paths.postgres_data / POSTGRES_LOGIN_RULES_FILENAME}",
                "-c",
                f"password_encryption={POSTGRES_PASSWORD_LOGIN}",
            )
        ),
    ]
    LOGGER.info("Starting bundled Postgres: %s", " ".join(command))
    process = subprocess.Popen(command, cwd=REPO_ROOT, env=_postgres_environment())
    try:
        _wait_for_postgres_pm_ready(process=process, data_dir=paths.postgres_data, timeout_seconds=90.0)
        _wait_for_ready(
            "Postgres",
            [
                _resolve_postgres_binary("pg_isready"),
                "-h",
                INTERNAL_POSTGRES_HOST,
                "-p",
                str(INTERNAL_POSTGRES_PORT),
                "-U",
                POSTGRES_USER,
                "-d",
                "postgres",
            ],
            process=process,
            timeout_seconds=90.0,
        )
    except BaseException:
        terminate_process(
            process,
            "postgres",
            timeout_seconds=BUNDLE_POSTGRES_SHUTDOWN_TIMEOUT_SECONDS,
        )
        raise
    return process


def build_launch_headless_command(
    runtime_config_path: Path,
    gateway_args: Sequence[str],
    *,
    env_path: Path | None,
    python_executable: str | None = None,
    refresh_external_skills: bool = False,
    skills_repositories: Sequence[str] = (),
) -> list[str]:
    command = [
        python_executable or sys.executable,
        "-u",
        str(REPO_ROOT / "docker" / "launch_headless.py"),
        "--config",
        str(runtime_config_path),
    ]
    if env_path is not None:
        command.extend(["--env", str(env_path)])
    if refresh_external_skills:
        command.append("--refresh-external-skills")
    for repository in skills_repositories:
        command.extend(["--skills-repository", repository])
    if gateway_args:
        command.extend(["--", *gateway_args])
    return command


def run_supervised_bundle(
    *,
    config: GatewayInstanceConfig,
    runtime_env: Mapping[str, str],
    env_path: Path | None,
    gateway_args: Sequence[str],
    bundled_nats_enabled: bool = True,
    refresh_external_skills: bool = False,
    skills_repositories: Sequence[str] = (),
) -> int:
    postgres_targets = collect_bundle_postgres_targets(config, env=runtime_env)
    login_refusal = passwordless_login_refusal(postgres_targets)
    if login_refusal:
        LOGGER.error("Bundle launch refused. %s", login_refusal)
        return 2
    postgres = start_postgres() if postgres_targets else None
    nats: subprocess.Popen[bytes] | None = None
    launcher: subprocess.Popen[bytes] | None = None
    stop_requested = False

    def _handle_signal(signum: int, _frame: object) -> None:
        nonlocal stop_requested
        stop_requested = True
        LOGGER.info("Received signal %s; shutting down bundled services.", signum)

    signal.signal(signal.SIGTERM, _handle_signal)
    signal.signal(signal.SIGINT, _handle_signal)

    try:
        refusal = prepare_bundle_config(
            config,
            runtime_env,
            env_path=env_path,
        )
        if refusal:
            LOGGER.error("Bundle launch refused. %s", refusal)
            return 2
        if bundled_nats_enabled:
            nats = start_local_nats(env=runtime_env, logger=LOGGER, cwd=REPO_ROOT,
                                    partitions=config.transport.queues.partitions,
                                    layout=config.layout,
                                    service_root=_bundle_paths().nats_root)
        else:
            LOGGER.info("Local NATS is disabled; using configured external NATS endpoint(s).")
        seed_postgres_from_targets(postgres_targets)

        # The launcher and every process read the saved settings file itself.
        launch_command = build_launch_headless_command(
            config.config_path,
            gateway_args,
            env_path=env_path,
            refresh_external_skills=refresh_external_skills,
            skills_repositories=skills_repositories,
        )
        LOGGER.info("Starting bundled headless launcher: %s", " ".join(launch_command))
        launcher = subprocess.Popen(
            launch_command,
            cwd=REPO_ROOT,
            env=dict(runtime_env),
            start_new_session=True,
        )

        process_list: list[tuple[str, subprocess.Popen[bytes]]] = []
        if postgres is not None:
            process_list.append(("postgres", postgres))
        if nats is not None:
            process_list.append(("nats", nats))
        process_list.append(("headless", launcher))
        processes = tuple(process_list)
        exit_name: str | None = None
        exit_code = 0
        while True:
            if stop_requested:
                break
            for name, process in processes:
                code = process.poll()
                if code is not None:
                    exit_name = name
                    exit_code = int(code)
                    LOGGER.warning("%s exited with code %s; stopping bundled runtime.", name, code)
                    stop_requested = True
                    break
            if stop_requested:
                break
            time.sleep(1.0)
        return exit_code if exit_name is not None else 0
    finally:
        if launcher is not None:
            terminate_process(
                launcher,
                "bundle-headless",
                timeout_seconds=BUNDLE_HEADLESS_SHUTDOWN_TIMEOUT_SECONDS,
            )
        if nats is not None:
            terminate_process(
                nats,
                "nats",
                timeout_seconds=BUNDLE_NATS_SHUTDOWN_TIMEOUT_SECONDS,
            )
        if postgres is not None:
            # Ensure this bundle supervisor holds no idle pooled PostgreSQL sessions
            # before sending SIGTERM (smart shutdown) to bundled PostgreSQL (C60).
            from storage.postgres_connection import close_postgres_pools

            close_postgres_pools()
            terminate_process(
                postgres,
                "postgres",
                timeout_seconds=BUNDLE_POSTGRES_SHUTDOWN_TIMEOUT_SECONDS,
            )


def _prepare_bundle_launcher_process() -> None:
    """Wire all runtime ports and verify startup completeness before starting the bundle."""
    from runtime_wiring import wire_launcher_ports

    wire_launcher_ports()


def main() -> int:
    _prepare_bundle_launcher_process()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    materialize_secret_file_envs()
    args = build_parser().parse_args()

    config_path = Path(args.config).expanduser().resolve()
    if not config_path.exists():
        raise SystemExit(f"No such instance config: {config_path}")

    # Refuse pre-0.10 instances before starting Postgres/NATS or running any
    # precheck/migration, and display the upgrade-in-order warning on the login
    # splash screen without modifying anything on disk.
    from runtime_settings.instance_config import inspect_instance_config_version

    try:
        version_status = inspect_instance_config_version(config_path)
    except (ValueError, FileNotFoundError) as exc:
        LOGGER.error("Bundle launch refused. %s", exc)
        return 2
    if version_status.requires_intermediate_upgrade:
        from assistant_gateway.upgrade_guard_web import serve_upgrade_required_splash

        return serve_upgrade_required_splash(version_status, env=os.environ, logger=LOGGER)

    try:
        precheck_launch_nats_policy(
            config_path,
            args.env,
            env_loader=load_env_file_values,
        )
    except (ValueError, FileNotFoundError) as exc:
        LOGGER.error("Bundle launch refused. %s", exc)
        return 2

    try:
        config = GatewayInstanceConfig.load_saved(config_path)
    except ValueError as exc:  # the file or settings this version refuses, with their reason
        LOGGER.error("Bundle launch refused. The settings in %s cannot be read: %s", config_path, exc)
        return 2
    try:
        validate_runtime_layout(config)
    except RuntimeLayoutError as exc:
        LOGGER.error("Bundle launch refused. %s", exc)
        return 2
    LOGGER.info("Loaded the saved instance config %s with voice %s.", config.config_path, _voice_summary(config))
    try:
        env_path = resolve_env_file_path(config, args.env)
    except ValueError as exc:
        LOGGER.error("Bundle launch refused. %s", exc)
        return 2
    gateway_args = list(args.gateway_args)
    if gateway_args and gateway_args[0] == "--":
        gateway_args = gateway_args[1:]

    ambient_env = dict(os.environ)
    upgrade_registry = default_upgrade_registry()
    try:
        pre_env_context = UpgradeStepContext(
            config=config,
            config_path=config_path,
            env_path=env_path,
            inherited_env=ambient_env,
            logger=LOGGER,
        )
        for upgrade_step in upgrade_registry.steps_for_phase(UpgradePhase.PRE_ENV_PREFLIGHT):
            pre_env_result = upgrade_step.run(pre_env_context)
            if pre_env_result.refusal:
                LOGGER.error("Bundle launch refused. %s", pre_env_result.refusal)
                return 2
        effective_env = build_process_env(
            config,
            env_path=env_path,
            base_env=ambient_env,
        )
    except ValueError as exc:
        LOGGER.error("Bundle launch refused. %s", exc)
        return 2
    use_process_timezone(effective_env)
    bundled_nats_enabled = local_nats_enabled_from_env(effective_env, default=True)
    if bundled_nats_enabled:
        apply_local_nats_env(effective_env)
    report_removed_runtime_config_copy(_bundle_paths().service_root)
    runtime_env = build_bundle_runtime_env(
        config,
        base_env=effective_env,
        ambient_env=ambient_env,
        bundled_nats_enabled=bundled_nats_enabled,
    )
    if bundled_nats_enabled:
        runtime_env["TEAM_LOCAL_NATS_ENABLED"] = "false"
    return run_supervised_bundle(
        config=config,
        runtime_env=runtime_env,
        env_path=env_path,
        gateway_args=gateway_args,
        bundled_nats_enabled=bundled_nats_enabled,
        refresh_external_skills=bool(args.refresh_external_skills),
        skills_repositories=tuple(args.skills_repository or ()),
    )


if __name__ == "__main__":
    raise SystemExit(main())
