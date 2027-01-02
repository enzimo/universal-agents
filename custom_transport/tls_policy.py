"""TLS policy between machines and NATS leaf-server configuration helpers (Phase 5).

Enforces the Phase 5 transport rules:

- Any NATS endpoint outside loopback (``127.0.0.1``, ``localhost``, ``::1``) MUST use
  ``tls://``; plaintext ``nats://`` across machines is refused.
- Loopback endpoints remain allowed on ``nats://`` for single-machine local deployments
  and for remote-host processes connecting to a local NATS leaf server.
- Provides TLS 1.2+ ``ssl.SSLContext`` construction and ``nats-server.conf`` generators
  for hub TLS + leaf-node listeners and remote-machine local leaf servers.
"""

from __future__ import annotations

import ipaddress
import logging
import re
import ssl
from pathlib import Path
from typing import Iterable, Optional, Sequence
from urllib.parse import urlsplit

from ua_kernel.nats_endpoints import validate_nats_endpoints_tls_policy

_LOGGER = logging.getLogger(__name__)


def require_tls_for_remote_nats_endpoints(
    endpoints: Iterable[str],
    *,
    allow_loopback_plaintext: bool = True,
) -> tuple[str, ...]:
    """Validate that every non-loopback NATS endpoint uses ``tls://`` and no list mixes plaintext with TLS."""

    return validate_nats_endpoints_tls_policy(
        endpoints,
        allow_loopback_plaintext=allow_loopback_plaintext,
    )


def build_nats_tls_context(
    *,
    ca_cert_path: Path,
    client_cert_path: Optional[Path] = None,
    client_key_path: Optional[Path] = None,
    check_hostname: bool = True,
) -> ssl.SSLContext:
    """Build a verified TLS 1.2+ SSLContext for connecting to a remote NATS hub or leaf port."""

    ca_path = Path(ca_cert_path)
    if not ca_path.is_file():
        raise FileNotFoundError(f"NATS TLS CA certificate not found: {ca_path}")
    ctx = ssl.create_default_context(purpose=ssl.Purpose.SERVER_AUTH, cafile=str(ca_path))
    ctx.minimum_version = ssl.TLSVersion.TLSv1_2
    ctx.check_hostname = bool(check_hostname)
    ctx.verify_mode = ssl.CERT_REQUIRED
    if client_cert_path is not None or client_key_path is not None:
        if client_cert_path is None or client_key_path is None:
            raise ValueError("Both client_cert_path and client_key_path are required for mTLS.")
        ctx.load_cert_chain(certfile=str(client_cert_path), keyfile=str(client_key_path))
    return ctx


def prepare_nats_tls_options(
    endpoints: Iterable[str],
    *,
    ca_cert_path: Optional[Path | str] = None,
    client_cert_path: Optional[Path | str] = None,
    client_key_path: Optional[Path | str] = None,
    check_hostname: bool = True,
    allow_loopback_plaintext: bool = True,
) -> tuple[tuple[str, ...], Optional[ssl.SSLContext]]:
    """Enforce remote NATS TLS policy and build an SSLContext only when endpoints use ``tls://``.

    ``nats-py`` treats any supplied ``tls`` context as requiring TLS for every server in the
    pool, so loopback-only ``nats://`` connections always receive ``None`` even when
    ``ca_cert_path`` is configured in settings.
    """

    normalized = require_tls_for_remote_nats_endpoints(
        endpoints,
        allow_loopback_plaintext=allow_loopback_plaintext,
    )
    uses_tls = any(urlsplit(ep).scheme.lower() == "tls" for ep in normalized)
    if not uses_tls:
        return normalized, None

    ca = Path(ca_cert_path) if ca_cert_path else None
    client_cert = Path(client_cert_path) if client_cert_path else None
    client_key = Path(client_key_path) if client_key_path else None
    if ca is not None:
        return normalized, build_nats_tls_context(
            ca_cert_path=ca,
            client_cert_path=client_cert,
            client_key_path=client_key,
            check_hostname=check_hostname,
        )
    if client_cert is not None or client_key is not None or not check_hostname:
        if (client_cert is None) != (client_key is None):
            raise ValueError("Both client_cert_path and client_key_path are required for mTLS.")
        if not check_hostname:
            _LOGGER.warning(
                "NATS TLS hostname verification is disabled without a custom CA certificate; "
                "any publicly trusted certificate will be accepted for any host. "
                "event=nats_tls_hostname_check_disabled_without_ca"
            )
        ctx = ssl.create_default_context(purpose=ssl.Purpose.SERVER_AUTH)
        ctx.minimum_version = ssl.TLSVersion.TLSv1_2
        ctx.check_hostname = bool(check_hostname)
        ctx.verify_mode = ssl.CERT_REQUIRED
        if client_cert is not None and client_key is not None:
            ctx.load_cert_chain(certfile=str(client_cert), keyfile=str(client_key))
        return normalized, ctx
    return normalized, None


_NATS_SUBJECT_TOKEN = re.compile(r"^[A-Za-z0-9_-]+$")


def _validate_nats_subject_token(value: str, *, field_name: str) -> str:
    text = str(value).strip()
    if not text or not _NATS_SUBJECT_TOKEN.fullmatch(text):
        raise ValueError(
            f"{field_name} must be a single NATS subject token (letters, digits, '_' or '-'): {value!r}"
        )
    return text


def _format_listen_address(host: str, port: int, *, field_name: str) -> str:
    if type(port) is not int or not (1 <= port <= 65535):
        raise ValueError(f"{field_name} port must be an integer between 1 and 65535, got {port!r}.")
    raw_host = str(host or "")
    if any(ch in raw_host for ch in ("\n", "\r", "\x00")):
        raise ValueError("NATS configuration strings must not contain newline or NUL characters.")
    text = raw_host.strip()
    if not text or any(ch.isspace() or ord(ch) < 32 or ord(ch) == 127 for ch in text):
        raise ValueError(f"{field_name} host must be non-empty without whitespace or control characters.")
    if text.startswith("[") and text.endswith("]"):
        inner = text[1:-1]
        try:
            ipaddress.IPv6Address(inner)
        except ValueError as exc:
            raise ValueError(f"{field_name} host has invalid bracketed IPv6 address: {host!r}") from exc
        formatted_host = f"[{inner}]"
    elif ":" in text:
        try:
            ipaddress.IPv6Address(text)
        except ValueError as exc:
            raise ValueError(f"{field_name} host has invalid IPv6 address: {host!r}") from exc
        formatted_host = f"[{text}]"
    else:
        formatted_host = text
    return f"{formatted_host}:{port}"


def _conf_str(value: str | Path) -> str:
    text = str(value)
    if any(ch in text for ch in ("\n", "\r", "\x00")):
        raise ValueError("NATS configuration strings must not contain newline or NUL characters.")
    escaped = text.replace("\\", "\\\\").replace('"', '\\"')
    return f'"{escaped}"'


def render_hub_tls_leafnode_block(
    *,
    cert_file: Path,
    key_file: Path,
    ca_file: Optional[Path] = None,
    leaf_listen_host: str = "0.0.0.0",
    leaf_listen_port: int = 7422,
    verify_client_cert: bool = False,
) -> str:
    """Render ``tls { ... }`` and ``leafnodes { ... }`` config blocks for a hub NATS server."""

    tls_lines = [
        f"  cert_file: {_conf_str(cert_file)}",
        f"  key_file: {_conf_str(key_file)}",
    ]
    if ca_file is not None:
        tls_lines.append(f"  ca_file: {_conf_str(ca_file)}")
    if verify_client_cert:
        tls_lines.append("  verify: true")

    leaf_tls = "\n".join(f"  {line}" for line in tls_lines)
    client_tls = "\n".join(tls_lines)
    listen_addr = _format_listen_address(
        leaf_listen_host, leaf_listen_port, field_name="leaf_listen"
    )
    return (
        f"tls {{\n{client_tls}\n}}\n\n"
        f"leafnodes {{\n"
        f"  listen: {_conf_str(listen_addr)}\n"
        f"  tls {{\n{leaf_tls}\n  }}\n"
        f"}}\n"
    )


def render_remote_leaf_server_config(
    *,
    hub_leaf_url: str,
    ca_file: Path,
    store_dir: Optional[Path] = None,
    listen_host: str = "127.0.0.1",
    listen_port: int = 4222,
    credentials_file: Optional[Path] = None,
    client_cert_file: Optional[Path] = None,
    client_key_file: Optional[Path] = None,
    server_name: str = "ua-remote-leaf",
    jetstream_domain: Optional[str] = None,
    hub_jetstream_domain: Optional[str] = None,
) -> str:
    """Render a complete local NATS leaf-node server config for a remote host machine.

    Refuses any non-TLS hub URL (unless explicitly loopback for local integration tests,
    which still work over ``tls://127.0.0.1:<port>``). Local host processes connect to
    ``127.0.0.1:<listen_port>`` so local traffic continues seamlessly even while the TLS
    WAN link to the hub is disconnected.

    Sets ``max_control_line: 32768`` so operator-mode host NATS user JWTs (up to 16 KiB)
    are accepted on reconnect. When ``hub_jetstream_domain`` is supplied (matching
    ``jetstream { domain: ... }`` on the hub) and ``store_dir`` is omitted, the leaf adds
    subject mappings for ``$JS.API.>`` and ``$KV.>`` to ``$JS.<hub_jetstream_domain>.API.>``
    so remote hosts reach hub JetStream streams and KV buckets transparently.
    """

    require_tls_for_remote_nats_endpoints((hub_leaf_url,), allow_loopback_plaintext=False)
    if (client_cert_file is None) != (client_key_file is None):
        raise ValueError("Both client_cert_file and client_key_file are required for mTLS.")
    remote_tls_lines = [f"        ca_file: {_conf_str(ca_file)}"]
    if client_cert_file is not None and client_key_file is not None:
        remote_tls_lines.append(f"        cert_file: {_conf_str(client_cert_file)}")
        remote_tls_lines.append(f"        key_file: {_conf_str(client_key_file)}")

    remote_lines = [f"      url: {_conf_str(hub_leaf_url)}"]
    if credentials_file is not None:
        remote_lines.append(f"      credentials: {_conf_str(credentials_file)}")
    remote_lines.append("      tls {\n" + "\n".join(remote_tls_lines) + "\n      }")

    js_block = ""
    if store_dir is not None:
        js_lines = [f"  store_dir: {_conf_str(store_dir)}"]
        if jetstream_domain:
            js_lines.append(f"  domain: {_conf_str(jetstream_domain)}")
        js_block = "jetstream {\n" + "\n".join(js_lines) + "\n}\n\n"

    mappings_block = ""
    if hub_jetstream_domain and store_dir is None:
        hub_dom = _validate_nats_subject_token(
            hub_jetstream_domain, field_name="hub_jetstream_domain"
        )
        mappings_block = (
            "mappings {\n"
            f'  "$JS.API.>": {_conf_str(f"$JS.{hub_dom}.API.>")}\n'
            f'  "$KV.>": {_conf_str(f"$JS.{hub_dom}.API.$KV.>")}\n'
            "}\n\n"
        )

    listen_addr = _format_listen_address(listen_host, listen_port, field_name="listen")
    return (
        f"server_name: {_conf_str(server_name)}\n"
        f"listen: {_conf_str(listen_addr)}\n"
        "max_control_line: 32768\n\n"
        f"{js_block}"
        f"{mappings_block}"
        "leafnodes {\n"
        "  remotes = [\n"
        "    {\n" + "\n".join(remote_lines) + "\n    }\n"
        "  ]\n"
        "}\n"
    )


def render_federation_peer_export_subjects(
    *,
    peer_installation: str,
    allowed_teams: Sequence[str],
) -> tuple[str, ...]:
    """Return the exact NATS export subjects for a federated peer installation.

    Each peer installation connects into its own isolated account with sender slot
    ``x-<peer_installation>`` and may publish only to the agreed local teams' work subjects
    (partitioning always runs inside the receiving account, never on cross-account imports).
    """

    validated_peer = _validate_nats_subject_token(
        peer_installation, field_name="peer_installation"
    )
    slot = f"x-{validated_peer}"
    validated_teams = sorted(
        {
            _validate_nats_subject_token(team, field_name="allowed_teams entry")
            for team in allowed_teams
        }
    )
    subjects: list[str] = []
    for team in validated_teams:
        subjects.append(f"ua.v1.{team}.{slot}.work.>")
    return tuple(subjects)


def render_federation_leaf_remote_block(
    *,
    peer_leaf_url: str,
    ca_file: Path,
    local_account: Optional[str] = None,
    credentials_file: Optional[Path] = None,
    client_cert_file: Optional[Path] = None,
    client_key_file: Optional[Path] = None,
    deny_imports: Sequence[str] = ("$JS.API.>", "$KV.>", "$OBJ.>", "$SYS.>"),
    deny_exports: Sequence[str] = ("$JS.API.>", "$KV.>", "$OBJ.>", "$SYS.>"),
) -> str:
    """Render one TLS-enforced inter-installation ``leafnodes.remotes`` entry.

    Blocks JetStream/KV/system subjects across the installation boundary so only explicit
    Protocol 1 work subjects travel between installations.
    """

    require_tls_for_remote_nats_endpoints((peer_leaf_url,), allow_loopback_plaintext=False)
    if (client_cert_file is None) != (client_key_file is None):
        raise ValueError("Both client_cert_file and client_key_file are required for mTLS.")
    tls_lines = [f"      ca_file: {_conf_str(ca_file)}"]
    if client_cert_file is not None and client_key_file is not None:
        tls_lines.append(f"      cert_file: {_conf_str(client_cert_file)}")
        tls_lines.append(f"      key_file: {_conf_str(client_key_file)}")
    lines = [f"    url: {_conf_str(peer_leaf_url)}"]
    if local_account:
        lines.append(f"    account: {_conf_str(local_account)}")
    if credentials_file is not None:
        lines.append(f"    credentials: {_conf_str(credentials_file)}")
    if deny_imports:
        rendered_in = ", ".join(_conf_str(s) for s in deny_imports)
        lines.append(f"    deny_imports: [{rendered_in}]")
    if deny_exports:
        rendered_out = ", ".join(_conf_str(s) for s in deny_exports)
        lines.append(f"    deny_exports: [{rendered_out}]")
    lines.append("    tls {\n" + "\n".join(tls_lines) + "\n    }")
    return "  {\n" + "\n".join(lines) + "\n  }"


__all__ = [
    "build_nats_tls_context",
    "prepare_nats_tls_options",
    "render_federation_leaf_remote_block",
    "render_federation_peer_export_subjects",
    "render_hub_tls_leafnode_block",
    "render_remote_leaf_server_config",
    "require_tls_for_remote_nats_endpoints",
]
