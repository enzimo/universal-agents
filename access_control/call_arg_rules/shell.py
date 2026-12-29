"""Shell command normalization, credential CLI blocking, loopback, and path-token rules.

The credential CLI and loopback rules are checked before a command runs. They read the
command the way a shell does, so that the ordinary ways of writing a command cannot
step around them:

- every simple command of a command line is checked, not only the first one: commands
  joined with ``;``, ``&&``, ``||``, ``|``, ``&`` or a new line, a subshell in
  parentheses, and an unquoted ``$(...)`` or backtick substitution
  (``_simple_commands``). Text inside quotes is one argument and is never split, so a
  commit message that mentions ``gh`` stays allowed;
- words that only introduce a command are skipped when finding its program:
  ``env``, ``command``, ``rtk``, ``exec``, ``nohup``, ``time``, the shell's own
  ``if``/``then``/``do``/``{``/``!`` words, their options and ``NAME=value``
  assignments, in any order (``_command_program``);
- the command string of a nested shell is checked whatever flags come with ``-c``
  (``bash -lc``, ``sh -e -c``), as ``custom_tools.path_rules`` already does for paths;
- a command the tokenizer cannot read (an unmatched quote in a comment or in a
  here-document's text) is still split on its operators instead of being let through;
- a loopback address is recognized in the old numeric spellings the system resolver
  still accepts (``2130706433``, ``0x7f000001``, ``0177.0.0.1``, ``127.1``, and ``0``
  as a URL host or ``host:port``), like ``access_control.ssh_network``, and in the
  Unicode digit and dot forms that URL libraries fold to ASCII.

These rules are a second line of defence. The boundary is the sandbox and the broker:
sandboxed code cannot read the credentials internal services require. A command can
still hide a program behind a script, a variable or a wrapper with its own arguments
(``sudo -u name``, ``xargs``, ``timeout 5``), and a bare integer host in a non-URL
argument (``nc 0 4222``) is left alone because it cannot be told from a count.
"""

from __future__ import annotations

import ipaddress
import json
import re
import shlex
import socket
import unicodedata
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
# Shells whose ``-c`` argument is itself a command line (the same set as
# ``custom_tools.path_rules.validate_shell_command_path_tokens_in_scope``).
_NESTED_SHELL_PROGRAMS = frozenset({"sh", "bash", "zsh"})
# How deep ``sh -c "sh -c ..."`` is followed.
_MAX_NESTED_SHELL_DEPTH = 4
# Characters the shell reads as operators when they are not quoted. A token made of
# them is never part of a command's words.
_OPERATOR_CHARS = "();<>|&`\n"
# Operators that redirect and so stay inside their command (``>``, ``>>``, ``<<``,
# ``2>&1``, ``&>``). Every other operator ends one simple command and starts the next.
_REDIRECTION_RE = re.compile(r"&?[<>]+&?")
# Where a command that cannot be tokenized is split instead.
_COMMAND_BOUNDARY_RE = re.compile(r"[;|&()`\n]+")
# Words that introduce a command without being its program: wrappers that take no
# argument of their own, and the shell's reserved words.
_COMMAND_PREFIX_WORDS = frozenset(
    {"env", "command", "rtk", "exec", "nohup", "time", "if", "then", "elif", "else", "do", "while", "until", "{", "!"}
)
# ``command -v`` and ``command -V`` look a program up; they do not run it.
_COMMAND_LOOKUP_OPTIONS = frozenset({"-v", "-V"})
# Programs whose arguments are their own script's, so ``0:10`` there is a range or a
# time far more often than a host and port.
_INTERPRETER_COMMANDS = frozenset({"python", "python3", "node"})
# Dots that URL libraries read as "." in a host name (UTS 46).
_UNICODE_HOST_DOTS = str.maketrans({"\u3002": ".", "\uff0e": ".", "\uff61": "."})
_LEGACY_IPV4_RE = re.compile(r"[0-9a-fx.]+")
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


def _simple_commands(command: str) -> list[list[str]]:
    """The words of each simple command in ``command``, in order (module docstring).

    Quotes are removed and quoted text stays one word. A command the tokenizer
    cannot read is read again with ``#`` comments dropped, and failing that is
    split on its operators, so an unmatched quote never hides the commands.
    """

    for commenters in ("", "#"):
        lexer = shlex.shlex(command, posix=True, punctuation_chars=_OPERATOR_CHARS)
        lexer.whitespace_split = True
        lexer.whitespace = " \t\r"  # a new line ends a command, so it is an operator here
        lexer.commenters = commenters
        try:
            tokens = list(lexer)
        except ValueError:
            continue
        commands: list[list[str]] = [[]]
        for token in tokens:
            # An empty token is a quoted empty argument (``''``), which is a word.
            if token and all(char in _OPERATOR_CHARS for char in token):
                if not _REDIRECTION_RE.fullmatch(token):
                    commands.append([])
                continue
            commands[-1].append(token)
        return [words for words in commands if words]
    return [
        words
        for piece in _COMMAND_BOUNDARY_RE.split(command)
        if (words := [cleaned for raw in piece.split() if (cleaned := raw.strip("'\""))])
    ]


def _is_assignment(word: str) -> bool:
    return "=" in word and not word.startswith("=")


def _command_program(words: list[str]) -> str:
    """The executable basename of one simple command, past the words that only introduce it."""

    index = 0
    while index < len(words):
        word = words[index]
        name = Path(word).name  # ``/usr/bin/env`` introduces a command like ``env``
        if name in _COMMAND_PREFIX_WORDS:
            index += 1
            if name == "rtk" and index < len(words) and words[index] == "proxy":
                index += 1
            if name == "command" and index < len(words) and words[index] in _COMMAND_LOOKUP_OPTIONS:
                return name
            while index < len(words) and words[index].startswith("-"):
                index += 1
        elif _is_assignment(word):
            index += 1
        else:
            return name
    return ""


def _nested_shell_commands(words: list[str]) -> list[str]:
    """The command lines this command gives to a shell with ``-c`` (also ``-lc``, ``-e -c``, ``-euo pipefail -c``)."""

    nested: list[str] = []
    for index, word in enumerate(words):
        if Path(word).name not in _NESTED_SHELL_PROGRAMS:
            continue
        flag_index = index + 1
        while flag_index < len(words) and words[flag_index].startswith("-"):
            flag = words[flag_index]
            flag_index += 1
            if flag.startswith("--"):
                continue
            if "c" in flag[1:]:
                if flag_index < len(words):
                    nested.append(words[flag_index])
                break
            if flag[-1] in "oO":
                flag_index += 1  # ``-o pipefail``, ``-euo pipefail``: the option's own argument
    return nested


def shell_command_program(command: str) -> str:
    """Return the effective executable basename of the first command in a shell command string."""

    commands = _simple_commands(command)
    return _command_program(commands[0]) if commands else ""


def blocked_credential_command(command: str) -> str:
    """Return the blocked credential CLI name invoked by ``command``, or empty string."""

    return _blocked_credential_command(command, depth=0)


def _blocked_credential_command(command: str, *, depth: int) -> str:
    for words in _simple_commands(command):
        program = _command_program(words)
        if program in BLOCKED_CREDENTIAL_COMMANDS:
            return program
        if depth >= _MAX_NESTED_SHELL_DEPTH:
            continue
        for nested_command in _nested_shell_commands(words):
            nested = _blocked_credential_command(nested_command, depth=depth + 1)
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


def _legacy_ipv4(host: str) -> ipaddress.IPv4Address | None:
    """An IPv4 address in a spelling only the system resolver reads, or None.

    ``ipaddress`` accepts four decimal parts only. ``getaddrinfo`` and the programs
    built on it also take ``2130706433``, ``0x7f000001``, ``0177.0.0.1`` and ``127.1``
    (``access_control.ssh_network._parse_ip_literal`` handles the same forms).
    """

    if not _LEGACY_IPV4_RE.fullmatch(host):
        return None
    try:
        return ipaddress.IPv4Address(socket.inet_aton(host))
    except (OSError, ValueError):
        return None


def _is_loopback_ip(host: str, *, zero_is_local: bool) -> bool:
    candidate = host.split("%", 1)[0]
    try:
        parsed = ipaddress.ip_address(candidate)
    except ValueError:
        legacy = _legacy_ipv4(candidate)
        # A lone ``0`` is this machine as a host, and a count or an exit code anywhere
        # else, so it counts only where the caller knows the word is a host.
        return legacy is not None and (legacy.is_loopback or (zero_is_local and legacy.is_unspecified))
    if parsed.is_loopback or parsed.is_unspecified:
        return True
    if isinstance(parsed, ipaddress.IPv6Address) and parsed.ipv4_mapped is not None:
        mapped = parsed.ipv4_mapped
        return mapped.is_loopback or mapped.is_unspecified
    return False


def _is_loopback_host(raw: str, *, zero_is_local: bool = False) -> bool:
    """Whether ``raw`` names this machine. ``zero_is_local``: ``raw`` is known to be a host (a URL's, or ``host:port``)."""

    # Programs that take URLs fold full-width digits and ideographic dots to ASCII first.
    host = _normalize_host_candidate(unicodedata.normalize("NFKC", raw).translate(_UNICODE_HOST_DOTS))
    if not host:
        return False
    if host in LOOPBACK_HOSTS or host.endswith(".localhost"):
        return True
    if _is_loopback_ip(host, zero_is_local=zero_is_local):
        return True
    return bool(re.fullmatch(r"127(?:\.\d{1,3}){0,3}", host))


def _loopback_url(command: str) -> str:
    for match in ANY_URL_RE.finditer(command):
        url = match.group(0)
        try:
            hostname = urlparse(url).hostname
        except ValueError:
            continue
        if hostname and _is_loopback_host(hostname, zero_is_local=True):
            return url
    return ""


def loopback_target(command: str) -> str:
    """Return the blocked localhost/loopback target referenced by ``command``, or empty string."""

    return _loopback_url(command) or _loopback_host_word(command, depth=0)


def _loopback_host_word(command: str, *, depth: int) -> str:
    """The first word of ``command`` (or of a nested shell's command) that names this machine as a host."""

    for words in _simple_commands(command):
        program = _command_program(words)
        # A bare host name counts only as an argument of a program that connects somewhere.
        network_context = program in LOOPBACK_NETWORK_COMMANDS
        zero_host_context = network_context and program not in _INTERPRETER_COMMANDS
        for word in words:
            candidate = word
            if "=" in word and not word.startswith(("http://", "https://")):
                # ``--proxy=127.0.0.1:3128`` and ``http_proxy=localhost:8080``: the value is what connects.
                candidate = word.split("=", 1)[1]
            elif word.startswith("-"):
                continue
            has_port = ":" in candidate
            if (has_port or network_context) and _is_loopback_host(
                candidate, zero_is_local=has_port and zero_host_context
            ):
                return candidate
        if depth >= _MAX_NESTED_SHELL_DEPTH:
            continue
        for nested_command in _nested_shell_commands(words):
            nested = _loopback_host_word(nested_command, depth=depth + 1)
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
