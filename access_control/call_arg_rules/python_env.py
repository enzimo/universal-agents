"""Python environment action, slug, package/argument, and command validation rules."""

from __future__ import annotations

import re
import shlex
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from python_env_lifecycle import request_environment_name

PYTHON_ENV_ACTIONS = frozenset({"create", "write_file", "inspect", "install", "run", "list", "delete"})
PYTHON_ENV_UNCONFINED_ACTIONS = frozenset({"install", "run"})
_PYTHON_ENV_SAFE_NAME_RE = re.compile(r"[^a-zA-Z0-9._-]+")

DEFAULT_PYTHON_CODE_PATH = "src/main.py"
PYTHON_COMMAND_NAMES = frozenset({"python", "python3", "python.exe"})
PYTHON_RUN_OPTIONS = frozenset({"-u", "-B", "-I", "-S", "-s", "-E", "-O", "-OO"})
SECRET_LITERAL_PATTERNS = (
    re.compile(r"\b(?:sk-[A-Za-z0-9_-]{16,}|gh[pousr]_[A-Za-z0-9_]{20,}|AKIA[0-9A-Z]{16})\b"),
    re.compile(r"(?i)\b(?:api[_-]?key|token|secret|password)\s*[:=]\s*['\"][^'\"]{8,}['\"]"),
)
RISKY_IMPORTS = frozenset(
    {
        "ftplib",
        "http",
        "httpx",
        "os",
        "pathlib",
        "requests",
        "shlex",
        "shutil",
        "smtplib",
        "socket",
        "subprocess",
        "urllib",
    }
)
RISKY_CALL_NAMES = frozenset({"compile", "eval", "exec", "open", "__import__"})
RISKY_ATTR_CALLS = frozenset(
    {
        "os.system",
        "os.popen",
        "subprocess.call",
        "subprocess.check_call",
        "subprocess.check_output",
        "subprocess.Popen",
        "subprocess.run",
        "shutil.rmtree",
        "socket.socket",
    }
)


def normalize_python_env_action(action: Any) -> str:
    """Normalize ``python_env(action=...)`` consistently for the tool and access hook."""

    return str(action or "").strip().lower()


def safe_python_env_slug(raw_name: Any) -> str:
    """Slugify an explicit ``python_env(env_name=...)``, returning ``""`` if invalid."""

    raw = str(raw_name or "").strip()
    if not raw:
        return ""
    slug = _PYTHON_ENV_SAFE_NAME_RE.sub("-", raw).strip(".-")
    return slug[:80] if slug else ""


def resolve_python_env_slug(env_name: Any, *, context_id: str | None) -> str:
    """Resolve an explicit or request-default ``python_env`` slug.

    Shared by ``custom_tools.python_env_tool._safe_env_name`` and
    ``custom_agents.call_access_checks._plan_python_env`` so both derive the
    exact same directory name when ``env_name`` is omitted or normalized.
    """

    raw = str(env_name or "").strip()
    if not raw:
        if not context_id:
            raise ValueError(
                "A default Python environment needs a verified request. Provide env_name for deliberate reuse."
            )
        return request_environment_name(context_id)
    slug = safe_python_env_slug(raw)
    if not slug:
        raise ValueError("env_name must contain a letter or number")
    return slug


def normalize_python_env_packages(packages: Any) -> list[str]:
    """Normalize ``python_env(action='install', packages=...)`` into package specifiers."""

    if packages is None or packages == "":
        return []
    if isinstance(packages, str):
        return shlex.split(packages)
    if isinstance(packages, Mapping):
        raise ValueError("packages must be a string or list of package specifiers")
    if isinstance(packages, Iterable):
        return [str(item).strip() for item in packages if str(item).strip()]
    raise ValueError("packages must be a string or list of package specifiers")


def normalize_python_env_args(args: Any) -> list[str]:
    """Normalize ``python_env(action='run', args=...)`` into script argument strings."""

    if args is None or args == "":
        return []
    if isinstance(args, str):
        return shlex.split(args)
    if isinstance(args, Mapping):
        raise ValueError("args must be a string or list")
    if isinstance(args, Iterable):
        return [str(item) for item in args]
    raise ValueError("args must be a string or list")


def is_python_command_name(raw_command: str) -> bool:
    name = Path(raw_command).name.lower()
    return name in PYTHON_COMMAND_NAMES or re.fullmatch(r"python\d+(?:\.\d+)?(?:\.exe)?", name) is not None


def parse_python_env_command(command: str) -> tuple[list[str], int]:
    """Validate ``python_env(action='run', command=...)`` syntax and return ``(tokens, script_index)``."""

    try:
        tokens = shlex.split(command)
    except ValueError as exc:
        raise ValueError(f"Invalid python_env command syntax: {exc}") from exc
    if not tokens:
        raise ValueError("python_env command mode requires a Python script command.")
    executable = tokens[0]
    if not is_python_command_name(executable):
        raise ValueError(
            "python_env command mode only supports Python interpreter commands "
            "that execute a .py script."
        )
    script_index: int | None = None
    for index, token in enumerate(tokens[1:], start=1):
        if token == "--":
            continue
        if token in {"-c", "-m"} or token.startswith("-c") or token.startswith("-m"):
            raise ValueError("python_env command mode blocks inline and module execution.")
        if token.startswith("-"):
            if token not in PYTHON_RUN_OPTIONS:
                raise ValueError(f"python_env command mode does not allow Python option {token!r}.")
            continue
        script_index = index
        break
    if script_index is None:
        raise ValueError("python_env command mode requires a .py script file.")
    if not tokens[script_index].endswith(".py"):
        raise ValueError("python_env command mode only supports Python script files.")
    return tokens, script_index


__all__ = [
    "DEFAULT_PYTHON_CODE_PATH",
    "PYTHON_COMMAND_NAMES",
    "PYTHON_ENV_ACTIONS",
    "PYTHON_ENV_UNCONFINED_ACTIONS",
    "PYTHON_RUN_OPTIONS",
    "RISKY_ATTR_CALLS",
    "RISKY_CALL_NAMES",
    "RISKY_IMPORTS",
    "SECRET_LITERAL_PATTERNS",
    "is_python_command_name",
    "normalize_python_env_action",
    "normalize_python_env_args",
    "normalize_python_env_packages",
    "parse_python_env_command",
    "resolve_python_env_slug",
    "safe_python_env_slug",
]
