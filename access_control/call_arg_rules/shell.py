"""Shell command normalization, credential CLI blocking, loopback, and path-token rules."""

from __future__ import annotations

import ipaddress
import json
import re
import shlex
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from access_control.sensitive_paths import (
    ENV_FILE_SUFFIX,
    PRIVATE_KEY_FILE_NAMES,
    SENSITIVE_SUFFIXES,
    is_sensitive_path,
)

BLOCKED_CREDENTIAL_COMMANDS = frozenset(
    {
        "bw",
        "gh",
        "gog",
        "keepass",
        "keepassxc",
        "keepassxc-cli",
        "op",
        "vault",
    }
)
URL_TOKEN_RE = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]*://")
ANY_URL_RE = re.compile(r"\b[A-Za-z][A-Za-z0-9+.-]*://[^\s\"'<>]+")
LOOPBACK_HOSTS = frozenset(
    {
        "localhost",
        "ip6-localhost",
        "ip6-loopback",
        "::",
        "::1",
        "0.0.0.0",
        "0:0:0:0:0:0:0:0",
        "0:0:0:0:0:0:0:1",
    }
)
LOOPBACK_NETWORK_COMMANDS = frozenset(
    {
        "curl",
        "http",
        "https",
        "wget",
        "nc",
        "ncat",
        "netcat",
        "telnet",
        "ssh",
        "socat",
        "nmap",
        "openssl",
        "python",
        "python3",
        "node",
    }
)
SAFE_SHELL_DEVICE_PATHS = frozenset({Path("/dev/null")})
# ``<object>.env`` in code, not a file: process.env (Node), import.meta.env
# (Vite), Deno.env, Bun.env.
_CODE_ENV_OBJECTS = frozenset({"process", "import.meta", "deno", "bun"})


def normalize_shell_commands(command: Any) -> list[Any]:
    """Normalize ``shell(command=...)`` into a list of command entries."""

    if isinstance(command, str):
        stripped = command.strip()
        if stripped.startswith("[") and stripped.endswith("]"):
            try:
                parsed = json.loads(stripped)
            except json.JSONDecodeError:
                return [command]
            if isinstance(parsed, list):
                return parsed
        return [command]
    if isinstance(command, list):
        return command
    return [command]


def validate_shell_command(command: Any) -> tuple[str, dict[str, Any]]:
    """Validate one shell command entry (string or dict), returning ``(cmd_str, options)``."""

    if isinstance(command, str):
        cmd = command.strip()
        if not cmd:
            raise ValueError("Command is required")
        return cmd, {}
    if isinstance(command, dict):
        normalized = dict(command)
        cmd = str(normalized.get("command") or "").strip()
        if not cmd:
            raise ValueError("Command object must contain a non-empty 'command' string")
        normalized["command"] = cmd
        return cmd, normalized
    raise ValueError("Command must be a string, dict, or list of those values")


def shell_command_program(command: str) -> str:
    """Return the effective executable basename of a shell command string."""

    try:
        tokens = shlex.split(command, posix=True)
    except ValueError:
        return ""
    if not tokens:
        return ""
    index = 0
    while index < len(tokens) and tokens[index] in {"env", "command", "rtk"}:
        index += 1
        if index < len(tokens) and tokens[index] == "proxy":
            index += 1
    while (
        index < len(tokens)
        and "=" in tokens[index]
        and not tokens[index].startswith("=")
    ):
        index += 1
    return Path(tokens[index]).name if index < len(tokens) else ""


def blocked_credential_command(command: str) -> str:
    """Return the blocked credential CLI name invoked by ``command``, or empty string."""

    program = shell_command_program(command)
    if program in BLOCKED_CREDENTIAL_COMMANDS:
        return program
    try:
        tokens = shlex.split(command, posix=True)
    except ValueError:
        return ""
    for index, token in enumerate(tokens[:-2]):
        if Path(token).name in {"sh", "bash", "zsh"} and tokens[index + 1] == "-c":
            nested = blocked_credential_command(tokens[index + 2])
            if nested:
                return nested
    return ""


def _normalize_host_candidate(raw: str) -> str:
    token = raw.strip().strip(".,;")
    if "@" in token:
        token = token.rsplit("@", 1)[1]
    if token.startswith("[") and "]" in token:
        return token[1 : token.index("]")].strip().lower()
    token = token.strip("[]")
    if ":" in token and token.count(":") == 1:
        token = token.split(":", 1)[0]
    return token.strip(".,;").lower()


def _is_loopback_ip(host: str) -> bool:
    candidate = host.split("%", 1)[0]
    try:
        parsed = ipaddress.ip_address(candidate)
    except ValueError:
        return False
    if parsed.is_loopback or parsed.is_unspecified:
        return True
    if isinstance(parsed, ipaddress.IPv6Address) and parsed.ipv4_mapped is not None:
        mapped = parsed.ipv4_mapped
        return mapped.is_loopback or mapped.is_unspecified
    return False


def _is_loopback_host(raw: str) -> bool:
    host = _normalize_host_candidate(raw)
    if not host:
        return False
    if host in LOOPBACK_HOSTS or host.endswith(".localhost"):
        return True
    if _is_loopback_ip(host):
        return True
    return bool(re.fullmatch(r"127(?:\.\d{1,3}){0,3}", host))


def _loopback_url(command: str) -> str:
    for match in ANY_URL_RE.finditer(command):
        url = match.group(0)
        try:
            hostname = urlparse(url).hostname
        except ValueError:
            continue
        if hostname and _is_loopback_host(hostname):
            return url
    return ""


def loopback_target(command: str) -> str:
    """Return the blocked localhost/loopback target referenced by ``command``, or empty string."""

    url = _loopback_url(command)
    if url:
        return url
    try:
        tokens = shlex.split(command, posix=True)
    except ValueError:
        return ""
    program = shell_command_program(command)
    network_context = program in LOOPBACK_NETWORK_COMMANDS
    for token in tokens:
        if "=" in token and not token.startswith(("http://", "https://")):
            _name, value = token.split("=", 1)
            if _loopback_url(value):
                return value
            continue
        candidate = token
        if candidate.startswith("-"):
            continue
        if ":" in candidate or network_context:
            if _is_loopback_host(candidate):
                return token
    for index, token in enumerate(tokens[:-2]):
        if Path(token).name in {"sh", "bash", "zsh"} and tokens[index + 1] == "-c":
            nested = loopback_target(tokens[index + 2])
            if nested:
                return nested
    return ""


def strip_redirection_prefix(token: str) -> str:
    candidate = re.sub(r"^\d*(?:>>?|<)", "", token, count=1)
    # ``shlex.split`` keeps adjacent command separators on redirect targets,
    # for example ``2>/dev/null;``. They are shell syntax, not filename bytes.
    return candidate.rstrip(";&|")


def bare_credential_file_name(word: str) -> bool:
    lowered = word.lower()
    if lowered.startswith(".") and is_sensitive_path(Path(lowered)):
        return True
    if lowered.endswith(ENV_FILE_SUFFIX) and lowered[: -len(ENV_FILE_SUFFIX)] not in _CODE_ENV_OBJECTS:
        return True
    return lowered in PRIVATE_KEY_FILE_NAMES or Path(lowered).suffix in SENSITIVE_SUFFIXES


def looks_like_shell_path_token(token: str) -> bool:
    if not token or URL_TOKEN_RE.match(token) or token.startswith("-"):
        return False
    candidate = strip_redirection_prefix(token)
    if not candidate or candidate in {".", ".."}:
        return bool(candidate)
    if candidate.startswith(("~", "/", "./", "../")):
        return True
    if "/" in candidate and ":" not in candidate and "%" not in candidate:
        return True
    return bare_credential_file_name(candidate)


__all__ = [
    "ANY_URL_RE",
    "BLOCKED_CREDENTIAL_COMMANDS",
    "LOOPBACK_HOSTS",
    "LOOPBACK_NETWORK_COMMANDS",
    "SAFE_SHELL_DEVICE_PATHS",
    "URL_TOKEN_RE",
    "bare_credential_file_name",
    "blocked_credential_command",
    "looks_like_shell_path_token",
    "loopback_target",
    "normalize_shell_commands",
    "shell_command_program",
    "strip_redirection_prefix",
    "validate_shell_command",
]
