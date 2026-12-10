"""Helpers for supervising the local Docker NATS/JetStream service in NATS operator mode.

The bundled server runs strictly in NATS operator mode (decisions 88, 100, 106):
- Operator, operator-signing, installation-account, account-signing, system-account,
  system-signing, and system-user NKeys live under ``InstanceLayout.trust_authority_dir``
  (mode 0600, dir 0700).
- ``nats-server.conf`` trusts the operator JWT, designates the system account, and uses
  NATS's ``FULL`` account resolver (``<service_root>/jwt``) with ``resolver_preload``
  carrying the installation account JWT (with the 96-partition mappings and fixed low
  ``issued_at=1`` so restarts never overwrite newer confirmed revocations in ``jwt/``)
  and the system account JWT. ``FULL`` resolver is required on nats-server 2.15.3 so
  ``OperatorModeRevoker`` can push ``$SYS.REQ.CLAIMS.UPDATE`` and confirm revocations
  via ``$SYS.REQ.SERVER.PING.ACCOUNTZ``.
- Shared ``NATS_USER``/``NATS_PASSWORD`` login and ``<service_root>/auth/credentials.json``
  have been deleted. ``nats-server`` receives none of the runtime's secrets in its
  environment (``env_secrets.environment_for``, process ``nats``) and no secret on its
  command line.
"""

from __future__ import annotations

import http.client
import io
import json
import logging
import os
from pathlib import Path
import re
import shutil
import socket
import subprocess
import time
from typing import Mapping, MutableMapping, NamedTuple

from custom_messages.wire.partitions import account_mappings, mapping_line
from custom_transport.protocol1.nats_operator import (
    CONNECT_LINE_ROOM_BYTES,
    BundledNatsOperatorKeys,
    NatsAccountSigningKeys,
    ensure_bundled_nats_operator_keys,
    sign_installation_account_jwt,
    sign_operator_jwt,
    sign_system_account_jwt,
)
from custom_transport.protocol1.private_files import write_private_file as _write_private_bytes
from env_secrets import PROCESS_NATS, environment_for
from runtime_settings.instance_layout import InstanceLayout
from runtime_settings.transport import reject_removed_nats_auth_env_vars


INTERNAL_NATS_HOST = "127.0.0.1"
INTERNAL_NATS_PORT = 4222
INTERNAL_NATS_MONITOR_PORT = 8222
# How long reading the bundled server's monitoring endpoint (bundled_running_room) may take in all:
# connecting, asking and the whole reply, under one deadline. It is on the same machine, so an
# answer takes milliseconds. This is the only bound on that wait: the Status page runs its storage
# check in a worker thread with no time limit of its own.
MONITOR_TIMEOUT_SECONDS = 2.0
# The longest reply read from that endpoint, headers included. The bundled server's /varz reply is
# a few kilobytes; a longer one is not that server answering, and is refused unread.
MONITOR_REPLY_LIMIT_BYTES = 1 << 20
LOCAL_NATS_ENABLED_ENV = "TEAM_LOCAL_NATS_ENABLED"
NATS_URL_ENV = "NATS_URL"
NATS_SERVERS_ENV = "NATS_SERVERS"
# The bundled server's JetStream store folder (its ``-sd``), which ``start_local_nats``, and
# nothing else, sets in the environment it is given, the one the runtime's processes get. The
# bundled server sets no max_file_store, so at each start it takes three quarters of the free
# space on that folder's disk, plus three quarters of what its streams already store there, as
# its room, and the Status page measures that disk (``assistant_gateway.storage_capacity``). A hand-off to child processes, not a setting: both
# launchers call ``start_local_nats`` (docker/launch_headless.py, and the bundle's
# docker/run_bundle.py, which then hands the headless launcher TEAM_LOCAL_NATS_ENABLED=false),
# so it is the one place that knows the server is the bundled one and where its store is. A
# value from team.env, or from the bundle container's own environment, is dropped
# (``drop_supplied_bundled_store_dir``). A headless launcher started directly cannot tell a
# value its container set from one the bundle handed it, so ``bundled_nats_store_dir`` accepts
# one only beside the bundled server's address; its own start of the server replaces any value.
# The ``_DIR`` ending keeps it clear of the secret-name check.
BUNDLED_NATS_STORE_DIR_ENV = "TEAM_BUNDLED_NATS_STORE_DIR"
_AUTH_DIR_NAME = "auth"
# FULL resolver JWT directory under the service root (persists operator-signed account updates).
_JWT_DIR_NAME = "jwt"
# The JetStream store directory under the service root, passed to nats-server as ``-sd``.
_STORE_DIR_NAME = "data"
# The message contract's server requirements (transport.yaml "server" and "limits"),
# which the bundled server's generated configuration applies.
CONTRACT_TRANSPORT_PATH = Path(__file__).resolve().parents[1] / "contracts" / "messages" / "v1" / "generated" / "transport.json"
_OPERATOR_JWT_FILE_NAME = "operator.jwt"
_SERVER_CONFIG_FILE_NAME = "nats-server.conf"
_LEGACY_CREDENTIALS_FILE_NAME = "credentials.json"


def local_nats_url(host: str = INTERNAL_NATS_HOST, port: int = INTERNAL_NATS_PORT) -> str:
    return f"nats://{host}:{port}"


def env_bool(env: Mapping[str, str], key: str, default: bool) -> bool:
    raw = str(env.get(key, "")).strip().lower()
    if not raw:
        return default
    return raw in {"1", "true", "yes", "on"}


def local_nats_enabled_from_env(env: Mapping[str, str] | None = None, *, default: bool = True) -> bool:
    values = os.environ if env is None else env
    if LOCAL_NATS_ENABLED_ENV in values:
        return env_bool(values, LOCAL_NATS_ENABLED_ENV, default)
    return default


def apply_local_nats_env(env: dict[str, str]) -> None:
    env[NATS_URL_ENV] = local_nats_url()
    env[NATS_SERVERS_ENV] = local_nats_url()
    env["NATS_JETSTREAM_ENABLED"] = "true"


def drop_supplied_bundled_store_dir(values: MutableMapping[str, str], *, source: str, logger: logging.Logger) -> None:
    """Remove a bundled store folder that ``source`` (team.env, the container's environment) supplied.

    Only ``start_local_nats`` sets ``BUNDLED_NATS_STORE_DIR_ENV``. One from anywhere else could
    point the Status page at a folder no server of this instance uses, so it is dropped and
    named; the bundled server, when this start runs it, sets its own afterwards.
    """

    supplied = values.pop(BUNDLED_NATS_STORE_DIR_ENV, None)
    if supplied is not None:
        logger.warning(
            "Ignoring %s from %s: only the start of the bundled NATS server sets it. "
            "event=bundled_nats_marker_dropped source=%s",
            BUNDLED_NATS_STORE_DIR_ENV,
            source,
            source,
        )


def bundled_nats_store_dir(env: Mapping[str, str], *, logger: logging.Logger | None = None) -> Path | None:
    """The bundled NATS server's store folder when this process uses that server; None otherwise.

    The folder counts only beside the bundled server's own address in both NATS_URL and
    NATS_SERVERS, which both launchers set when they start that server. A folder beside any
    other address, or one that is not an absolute path, is ignored with a warning, so the
    Status page never measures a folder the server it uses does not keep its store in. The
    addresses are not logged: an operator's address can carry a password. Absent, it gives
    None without a log line; the caller says once that the room is not checked.
    """

    raw = str(env.get(BUNDLED_NATS_STORE_DIR_ENV) or "").strip()
    if not raw:
        return None
    folder = Path(raw)
    local = local_nats_url()
    url = str(env.get(NATS_URL_ENV) or "").strip()
    servers = [item.strip() for item in str(env.get(NATS_SERVERS_ENV) or "").split(",") if item.strip()]
    bundled_address = url == local and servers == [local]
    if bundled_address and folder.is_absolute():
        return folder
    (logger or logging.getLogger(__name__)).warning(
        "Ignoring %s: this process does not use the bundled NATS server at %s, or the folder is not an "
        "absolute path, so the Status page does not check the message server's room. "
        "event=bundled_nats_marker_ignored folder=%s bundled_address=%s absolute=%s",
        BUNDLED_NATS_STORE_DIR_ENV,
        local,
        raw,
        bundled_address,
        folder.is_absolute(),
    )
    return None


class RunningRoom(NamedTuple):
    """The bundled server's room as it runs and what its streams store, from one ``/varz`` reply.

    Both from the same reply, so whether the server already refuses new messages compares two
    figures taken at the same moment (``assistant_gateway.storage_capacity``).
    """

    room: int  # jetstream.config.max_storage: the room it took when it last started
    stored: int  # jetstream.stats.storage: what its file streams store now, counted as NATS counts it


def bundled_running_room(port: int | None = None, *, timeout: float = MONITOR_TIMEOUT_SECONDS) -> RunningRoom:
    """The bundled server's room as it runs and what its streams store, from its ``/varz``.

    The server takes its room once, when it starts (three quarters of the free space on its
    store's disk plus three quarters of what its streams store, since its configuration sets no
    max_file_store), and checks every new or changed stream against it until it starts again,
    whatever the disk shows meanwhile; it refuses every new message once its streams store more
    than that room. So these figures, not the disk, tell whether it refuses new streams or new
    messages now (Status page, ``assistant_gateway.storage_capacity``). They come from the
    loopback monitoring port ``start_local_nats`` always opens (``port`` for a test's own server),
    read as ``_monitor_get`` reads it. Raises ``OSError`` when the endpoint does not answer in
    time, answers other than 200 (a redirect included, which is not followed), answers at more than
    ``MONITOR_REPLY_LIMIT_BYTES`` or with a reply that is not valid HTTP, and ``ValueError`` when the
    reply is not JSON or lacks either figure as a whole number of 0 or more.
    """

    reply = json.loads(_monitor_get(INTERNAL_NATS_MONITOR_PORT if port is None else port, "/varz", timeout=timeout))
    jetstream = reply.get("jetstream") if isinstance(reply, dict) else None
    return RunningRoom(room=_varz_bytes(jetstream, "config", "max_storage"), stored=_varz_bytes(jetstream, "stats", "storage"))


def _varz_bytes(jetstream: object, part: str, key: str) -> int:
    """The byte figure ``jetstream.<part>.<key>`` of a ``/varz`` reply; ``ValueError`` when it is not a whole number of 0 or more."""

    section = jetstream.get(part) if isinstance(jetstream, dict) else None
    value = section.get(key) if isinstance(section, dict) else None
    if type(value) is not int or value < 0:  # a JSON true is refused too
        raise ValueError(f"the monitoring endpoint reports no jetstream.{part}.{key} (got {value!r})")
    return value


class _ReadReply:
    """A reply already read in full, in the shape ``http.client.HTTPResponse`` reads from."""

    def __init__(self, raw: bytes) -> None:
        self._raw = raw

    def makefile(self, *_args: object, **_kwargs: object) -> io.BytesIO:
        return io.BytesIO(self._raw)


def _monitor_get(port: int, path: str, *, timeout: float) -> bytes:
    """The body of a GET of ``path`` on the loopback monitoring port, read within ``timeout`` in all.

    The whole reply is read first, under one monotonic deadline and at most
    ``MONITOR_REPLY_LIMIT_BYTES``, and only then parsed by ``http.client``. Its own connection
    reads would wait up to the socket timeout at every step, so a reply sent a few bytes at a
    time could hold the storage check far longer than the timeout. Nothing is followed (a
    redirect is a reply that is not 200), and no HTTP proxy the environment names is used.
    """

    deadline = time.monotonic() + timeout
    raw = bytearray()
    with socket.create_connection((INTERNAL_NATS_HOST, port), timeout=timeout) as connection:
        connection.settimeout(_time_left(deadline))
        connection.sendall(
            f"GET {path} HTTP/1.1\r\nHost: {INTERNAL_NATS_HOST}:{port}\r\nConnection: close\r\n\r\n".encode("ascii")
        )
        while True:
            connection.settimeout(_time_left(deadline))
            chunk = connection.recv(65536)
            if not chunk:  # the endpoint closed the connection: the reply is complete
                break
            raw += chunk
            if len(raw) > MONITOR_REPLY_LIMIT_BYTES:
                raise OSError(f"the monitoring endpoint's reply is longer than {MONITOR_REPLY_LIMIT_BYTES} bytes")
    response = http.client.HTTPResponse(_ReadReply(bytes(raw)), method="GET")  # type: ignore[arg-type]
    try:
        response.begin()
        body = response.read()
    except http.client.HTTPException as exc:
        # A reply cut off (a server stopping), or one that is not HTTP: the endpoint did not answer
        # properly, so callers treat it as not answering.
        raise OSError(f"the monitoring endpoint's reply is not valid HTTP: {type(exc).__name__}: {exc}") from exc
    if response.status != 200:
        raise OSError(f"the monitoring endpoint answered {response.status} {response.reason}")
    return body


def _time_left(deadline: float) -> float:
    """The seconds left before ``deadline``; ``TimeoutError`` when none are."""

    left = deadline - time.monotonic()
    if left <= 0:
        raise TimeoutError("the monitoring endpoint did not finish its reply in time")
    return left


def resolve_nats_service_root(env: Mapping[str, str] | None = None) -> Path:
    values = dict(env or os.environ)
    return Path(values.get("TEAM_NATS_SERVICE_ROOT") or "/data/services/nats").expanduser().resolve()


def nats_log_tail(service_root: Path, *, max_files: int = 3, max_lines_per_file: int = 80) -> str:
    log_dir = service_root / "log"
    if not log_dir.exists():
        return f"NATS log directory does not exist: {log_dir}"
    candidates = [path for path in log_dir.iterdir() if path.is_file()]
    if not candidates:
        return f"NATS log directory is empty: {log_dir}"
    candidates.sort(key=lambda path: path.stat().st_mtime, reverse=True)
    sections = []
    for path in candidates[:max_files]:
        try:
            lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError as exc:
            rendered = f"Could not read {path}: {exc}"
        else:
            rendered = "\n".join(lines[-max_lines_per_file:])
        sections.append(f"--- NATS log tail: {path} ---\n{rendered}")
    return "\n".join(sections)


_LISTENING = "Listening for client connections on"
_READY = "Server is ready"
_PORT_TAKEN = re.compile(r"listen tcp (\S+): bind: address already in use")


def _startup_output(startup_log_path: Path, offset: int, pid: int) -> str:
    """The lines the server of this start wrote to the startup log every start appends to.

    The offset drops what earlier starts wrote. A start of the same instance that overlaps
    this one appends to the file at the same time, so its server's ready or "address
    already in use" lines can follow the offset too. nats-server begins every log line
    with ``[<pid>] ``, so only the lines of this start's server count. Lines without the
    prefix (an error printed before the server's logger starts) matter only once the
    server has exited, and that message carries the whole log tail.
    """

    prefix = f"[{pid}] "
    with startup_log_path.open("rb") as log:
        log.seek(offset)
        text = log.read().decode("utf-8", errors="replace")
    return "\n".join(line for line in text.splitlines() if line.startswith(prefix))


def _port_taken_message(address: str, store_dir: Path) -> str:
    """The refusal when this start's server found its address taken, with advice that is safe to follow.

    The ports are fixed, so the holder can be this team's own server (the team is still
    running, or a start ended abruptly and left it), or the server or program of another
    team or service on the same machine. Only this team's own server can safely be
    stopped, and only when the team is not running; its command line carries this team's
    store directory (``-sd``), which tells the cases apart. This start never stops or
    adopts the holder itself.
    """

    return (
        f"The local NATS server cannot start: {address} is already in use. Run `ps -ef | grep nats-server` "
        f"to list the running nats-server processes. One started with `-sd {store_dir}` belongs to this team. "
        "If this team is running, stop the team first, and do not stop that nats-server by hand; a maintenance "
        "command that starts its own local NATS server runs only while the "
        "team is stopped. If nothing of this team is running, that nats-server was left over from a start that "
        "ended abruptly: stop it, then start again. If no nats-server shows that directory, another team or "
        "program holds the address, so do not stop it from here: free the port deliberately, or set "
        "TEAM_LOCAL_NATS_ENABLED=false and configure NATS_URL/NATS_SERVERS for this team's own external NATS server."
    )


def _wait_for_nats_ready(
    process: subprocess.Popen[bytes],
    *,
    logger: logging.Logger,
    service_root: Path,
    startup_log_path: Path,
    offset: int,
    timeout_seconds: float = 30.0,
) -> None:
    """Return once the server this start launched says it listens and is ready, while it still runs.

    Another server answering on the port is not readiness. The server runs in its own
    session, so one left over from an earlier start (a launcher that crashed, or a team
    still running) can keep the port, and so can another team's server on the same
    machine; this start's server then stops with "address already in use", and the start
    must refuse with the address its server reported (``_port_taken_message``) instead of
    going on with the old one. Both the ready lines and the "address already in use" line
    count only when this start's server wrote them (``_startup_output``).
    """

    deadline = time.time() + timeout_seconds
    while True:
        code = process.poll()
        output = _startup_output(startup_log_path, offset, process.pid)
        if code is not None:
            taken = _PORT_TAKEN.search(output)
            if taken is not None:
                raise RuntimeError(_port_taken_message(taken.group(1), service_root / _STORE_DIR_NAME))
            raise RuntimeError(
                f"NATS process exited before becoming ready with code {code}.\n{nats_log_tail(service_root)}"
            )
        if _LISTENING in output and _READY in output and process.poll() is None:
            return
        if time.time() >= deadline:
            logger.warning(
                "NATS did not become ready before timeout; diagnostics follow.\n%s", nats_log_tail(service_root)
            )
            raise RuntimeError(
                f"The local NATS server did not say it was ready within {timeout_seconds:g} seconds."
            )
        time.sleep(0.25)


def stop_local_nats(
    process: subprocess.Popen[bytes],
    *,
    logger: logging.Logger,
    terminate_seconds: float = 10.0,
    kill_seconds: float = 5.0,
) -> None:
    """Stop and reap a local NATS server this process started; a slow stop is logged, never raised.

    SIGTERM lets the server finish its JetStream writes; one still running after
    ``terminate_seconds`` is killed. A server that has not exited even ``kill_seconds``
    after SIGKILL is logged as an error with its pid instead of raising: callers stop it
    on their way out of another error (a failed start, a failed maintenance run), and
    that error is the one the operator needs to see. Only the given child process is
    signalled, never a pid read from a log or found on a port, so a port holder this
    process did not start is never stopped here.
    """

    if process.poll() is not None:
        return
    logger.info("Stopping the local NATS server. event=local_nats_stop pid=%s", process.pid)
    # Popen skips the signal when the process has exited meanwhile, so a reused pid is never signalled.
    process.terminate()
    try:
        process.wait(timeout=terminate_seconds)
        return
    except subprocess.TimeoutExpired:
        logger.warning(
            "The local NATS server did not stop within %g seconds of SIGTERM; killing it. "
            "event=local_nats_stop_killed pid=%s",
            terminate_seconds,
            process.pid,
        )
    process.kill()
    try:
        process.wait(timeout=kill_seconds)
    except subprocess.TimeoutExpired:
        logger.error(
            "The local NATS server did not exit within %g seconds of SIGKILL and may still hold its ports. "
            "event=local_nats_stop_failed pid=%s",
            kill_seconds,
            process.pid,
        )


def _write_private_file(path: Path, content: str) -> None:
    """Atomically write a file readable only by the service owner using private_files (SEC-05)."""

    path.parent.mkdir(parents=True, exist_ok=True)
    os.chmod(path.parent, 0o700)
    _write_private_bytes(path, content.encode("utf-8"))


def contract_server_settings(path: Path = CONTRACT_TRANSPORT_PATH) -> tuple[dict[str, object], int, str]:
    """What the message contract asks of every NATS server: JetStream settings, control line and minimum version.

    ``sync_interval: always`` makes a confirmed JetStream write reach the disk
    before the server confirms it, so "record before publish" and "admit before
    acknowledge" hold through a power loss. ``max_control_line`` fits the largest
    host credential (``max_credential_bytes``) and the rest of the CONNECT line.
    """

    transport = json.loads(path.read_text(encoding="utf-8"))
    server = transport["server"]
    control_line = int(transport["limits"]["max_credential_bytes"]) + CONNECT_LINE_ROOM_BYTES
    return dict(server["jetstream"]), control_line, str(server["minimum_version"])


def mappings_block(partitions: int) -> str:
    """The server configuration's top-level ``mappings`` block at ``partitions`` (contract README, "Partitions").

    Used by ``scripts/write_nats_mapping_config.py`` and external operator-mode setup helpers.
    ``ValueError`` for a count no installation may choose.
    """

    lines = "".join(f"  {mapping_line(source, target)}\n" for source, target in sorted(account_mappings(partitions).items()))
    return "mappings {\n" + lines + "}\n"


def write_local_nats_server_config(
    service_root: Path,
    *,
    operator_keys: BundledNatsOperatorKeys,
    account_signing_keys: NatsAccountSigningKeys,
    partitions: int,
) -> Path:
    """Write the private operator-mode server configuration (FULL resolver + resolver_preload).

    The preloaded installation account JWT carries the ``partitions`` subject mappings and is
    signed with fixed ``issued_at=1`` so restarting ``nats-server`` preserves newer account JWTs
    (carrying confirmed revocations) already stored in ``<service_root>/jwt`` (C01).
    """

    jetstream, control_line, _minimum = contract_server_settings()
    # Validate inputs and sign all JWTs before creating any directory or file on disk (C11).
    operator_jwt = sign_operator_jwt(operator_keys)
    system_jwt = sign_system_account_jwt(operator_keys)
    installation_jwt = sign_installation_account_jwt(
        operator_keys,
        account_signing_keys,
        partitions=partitions,
    )

    auth_dir = service_root / _AUTH_DIR_NAME
    jwt_dir = service_root / _JWT_DIR_NAME
    jwt_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(jwt_dir, 0o700)

    operator_jwt_path = auth_dir / _OPERATOR_JWT_FILE_NAME
    _write_private_file(operator_jwt_path, operator_jwt + "\n")

    config_payload = {
        "operator": str(operator_jwt_path),
        "system_account": operator_keys.system_account_key.public_key,
        "resolver": {
            "type": "full",
            "dir": str(jwt_dir),
            "allow_delete": False,
            "interval": "2m",
        },
        "resolver_preload": {
            operator_keys.system_account_key.public_key: system_jwt,
            account_signing_keys.account_public_key: installation_jwt,
        },
        "max_control_line": control_line,
        "jetstream": dict(sorted(jetstream.items())),
    }
    config_path = auth_dir / _SERVER_CONFIG_FILE_NAME
    _write_private_file(config_path, json.dumps(config_payload, indent=2, sort_keys=True) + "\n")
    # Remove any retired pre-0.10 plaintext shared-login credentials.json left over from an upgrade (F5-06/F-11).
    legacy_credentials = auth_dir / _LEGACY_CREDENTIALS_FILE_NAME
    try:
        os.lstat(legacy_credentials)
    except FileNotFoundError:
        pass
    else:
        try:
            legacy_credentials.unlink()
            logging.getLogger(__name__).info(
                "Removed retired pre-0.10 bundled NATS credentials file after switching to operator mode. "
                "event=local_nats_legacy_credentials_removed path=%s",
                legacy_credentials,
            )
        except OSError as exc:
            logging.getLogger(__name__).warning(
                "Could not remove retired pre-0.10 bundled NATS credentials file. "
                "event=local_nats_legacy_credentials_remove_failed path=%s error=%s",
                legacy_credentials,
                exc,
            )
    return config_path


def _version_tuple(text: str) -> tuple[int, ...] | None:
    match = re.search(r"v?(\d+)\.(\d+)\.(\d+)", text)
    return tuple(int(part) for part in match.groups()) if match else None


def report_server_below_contract(version_output: str, logger: logging.Logger) -> None:
    """Log an error when the bundled server is older than the contract's minimum, or its version is unreadable.

    The images and install.sh pin a server that meets it; this names an older
    hand-installed one.
    """

    _jetstream, _control_line, minimum = contract_server_settings()
    found, needed = _version_tuple(version_output), _version_tuple(minimum)
    if found is None or needed is None or found < needed:
        logger.error(
            "The bundled NATS server is older than the message contract requires, or its version could not be read. "
            "event=nats_server_below_contract_minimum found=%r minimum=%s",
            version_output,
            minimum,
        )


def start_local_nats(
    *,
    env: MutableMapping[str, str],
    logger: logging.Logger,
    cwd: Path,
    partitions: int,
    layout: InstanceLayout,
    service_root: Path | None = None,
) -> subprocess.Popen[bytes]:
    """Start the bundled NATS server in operator mode with partition mappings and FULL resolver.

    Refuses legacy ``NATS_USER``/``NATS_PASSWORD`` variables, ensures operator/account/system
    NKeys in ``layout.trust_authority_dir`` (mode 0600), writes the operator-mode server config,
    and records ``BUNDLED_NATS_STORE_DIR_ENV`` in ``env`` once the server is ready.

    A start that fails after launching the server (it timed out, its startup log
    could not be read, or it was interrupted) stops and reaps that server before
    raising. The caller never receives the process when the start fails, and the
    server runs in its own session, so nothing else would stop it: it would keep the
    ports, and the next start would be refused with "already in use".
    """
    reject_removed_nats_auth_env_vars(env)
    if shutil.which("nats-server") is None:
        raise RuntimeError(
            "Local NATS is enabled, but nats-server is not installed. "
            "Rebuild the image with INSTALL_NATS=true or set TEAM_LOCAL_NATS_ENABLED=false "
            "and configure NATS_URL/NATS_SERVERS for an external server."
        )
    root = service_root or resolve_nats_service_root(env)
    data_dir = root / _STORE_DIR_NAME
    log_dir = root / "log"
    data_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    server_env = environment_for(PROCESS_NATS, env)
    version_check = subprocess.run(
        ["nats-server", "--version"],
        check=False,
        cwd=cwd,
        env=server_env,
        capture_output=True,
        text=True,
    )
    version_output = "\n".join(
        part for part in (version_check.stdout.strip(), version_check.stderr.strip()) if part
    ).strip()
    if version_output:
        log = logger.info if version_check.returncode == 0 else logger.warning
        log("Bundled NATS server version: %s", version_output)
    report_server_below_contract(version_output, logger)

    operator_keys, account_signing_keys, created_keys = ensure_bundled_nats_operator_keys(layout)
    if created_keys:
        logger.info(
            "Created bundled NATS operator-mode keys. event=local_nats_operator_keys_created dir=%s",
            layout.trust_authority_dir,
        )
    server_config = write_local_nats_server_config(
        root,
        operator_keys=operator_keys,
        account_signing_keys=account_signing_keys,
        partitions=partitions,
    )

    command = [
        "nats-server",
        "-js",
        "-sd",
        str(data_dir),
        "-a",
        INTERNAL_NATS_HOST,
        "-p",
        str(INTERNAL_NATS_PORT),
        "-m",
        str(INTERNAL_NATS_MONITOR_PORT),
        "-c",
        str(server_config),
    ]
    startup_log_path = log_dir / "nats-server-startup.log"
    logger.info("Starting local NATS/JetStream: %s", " ".join(command))
    logger.info("Writing local NATS startup output to %s", startup_log_path)
    offset = startup_log_path.stat().st_size if startup_log_path.exists() else 0
    startup_log = startup_log_path.open("ab")
    try:
        process = subprocess.Popen(
            command,
            cwd=cwd,
            env=server_env,
            stdout=startup_log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    finally:
        startup_log.close()
    try:
        _wait_for_nats_ready(
            process, logger=logger, service_root=root, startup_log_path=startup_log_path, offset=offset
        )
    except BaseException:
        # BaseException: an interrupt (Ctrl-C in a maintenance run) must not leave the server running either.
        if process.poll() is None:
            logger.warning(
                "The local NATS start failed; stopping the server it launched. "
                "event=local_nats_start_cleanup pid=%s",
                process.pid,
            )
            stop_local_nats(process, logger=logger)
        raise
    env[BUNDLED_NATS_STORE_DIR_ENV] = str(data_dir.absolute())
    return process
