"""Cycle-free shared argument normalization and input-validation rules for multi-decision tools.

Both the tool implementations and ``custom_agents.call_access_checks`` call
these cycle-free shared helpers so the pre-tool access hook and the tools agree
on case/whitespace normalization, boolean coercion, and input-only rejection
guards (preventing missed secondary checks or unnecessary grant consumption on
invalid inputs). ``lookup_pending_aar_review_for_lesson`` reads the task
manager's review record synchronously so both sides apply the same review
eligibility checks.

This module intentionally has zero imports from ``custom_agents`` or other
``custom_tools`` modules so the production runtime import graph remains acyclic.
"""

from __future__ import annotations

import json
import logging
import math
import re
import shlex
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional
from urllib.parse import urlparse

from access_control.sensitive_paths import (
    ENV_FILE_SUFFIX,
    PRIVATE_KEY_FILE_NAMES,
    SENSITIVE_SUFFIXES,
    is_sensitive_path,
)
from custom_messages.contracts.access_v2 import AccessLevel
from custom_messages.enums import AfterActionReportReviewStatus
from python_env_lifecycle import request_environment_name

PYTHON_ENV_ACTIONS = frozenset({"create", "write_file", "inspect", "install", "run", "list", "delete"})
PYTHON_ENV_UNCONFINED_ACTIONS = frozenset({"install", "run"})
_PYTHON_ENV_SAFE_NAME_RE = re.compile(r"[^a-zA-Z0-9._-]+")
_REPORT_SITE_KIND = "report"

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

# Shared broker-reachability constants and endpoints for fn:web_research and fn:tool_setup.
EXA_API_BASE_URL = "https://api.exa.ai"
EXA_SEARCH_PATH = "/search"
EXA_CONTENTS_PATH = "/contents"
EXA_SEARCH_URL = f"{EXA_API_BASE_URL}{EXA_SEARCH_PATH}"
EXA_CONTENTS_URL = f"{EXA_API_BASE_URL}{EXA_CONTENTS_PATH}"
BRAVE_SEARCH_BASE_URL = "https://api.search.brave.com/res/v1"
BRAVE_WEB_SEARCH_PATH = "/web/search"
BRAVE_LLM_CONTEXT_PATH = "/llm/context"
BRAVE_WEB_SEARCH_URL = f"{BRAVE_SEARCH_BASE_URL}{BRAVE_WEB_SEARCH_PATH}"
BRAVE_LLM_CONTEXT_URL = f"{BRAVE_SEARCH_BASE_URL}{BRAVE_LLM_CONTEXT_PATH}"
CRAWL4AI_CRAWL_PATH = "/crawl"
TOOL_SETUP_BROKER_PROVIDER = "tool_setup"
TOOL_SETUP_BROKER_ACTION = "status"
BRAVE_SAFESEARCH_VALUES = frozenset({"off", "moderate", "strict"})
BRAVE_CONTEXT_THRESHOLD_MODES = frozenset({"disabled", "strict", "balanced", "lenient"})
MIN_SCREENSHOT_VIEWPORT_PX = 1
MAX_SCREENSHOT_VIEWPORT_PX = 4000
TOOL_SETUP_MAX_TOOLS = 12


def parse_bool_arg(value: Any, *, default: bool = False) -> bool:
    """Coerce a tool boolean argument the same way Strands / Pydantic schemas do.

    Crucially, string ``"false"`` / ``"0"`` / ``"no"`` / ``"off"`` / ``""``
    return ``False`` rather than Python's ``bool("false") == True``.
    """

    if isinstance(value, bool):
        return value
    if value is None:
        return default
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"1", "true", "yes", "on", "t", "y"}:
            return True
        if normalized in {"0", "false", "no", "off", "f", "n", ""}:
            return False
        return default
    return bool(value)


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


def normalize_site_kind(value: Any) -> str:
    """Normalize a single-page site kind string, defaulting empty values to ``'article'``."""

    text = str(value).strip() if value is not None else ""
    return text.lower().replace("-", "_").replace(" ", "_") or "article"


def is_report_site_kind(site_kind: Any) -> bool:
    """Whether ``site_kind`` normalizes to the coder-critic ``report`` kind."""

    return normalize_site_kind(site_kind) == _REPORT_SITE_KIND


def parse_after_action_report_review_status(
    status: Any,
) -> Optional[AfterActionReportReviewStatus]:
    """Parse an after-action report review status string (case- and whitespace-insensitive)."""

    normalized = str(status or "").strip().lower()
    for item in AfterActionReportReviewStatus:
        if normalized == item.value:
            return item
    return None


@dataclass(frozen=True)
class KnowledgeLesson:
    """The page a review saves: its name, title, summary and text, and the revision edited (0 creates)."""

    page: str = ""
    title: str = ""
    # Omitted keeps an existing page's summary; an empty string clears it.
    summary: Optional[str] = None
    body: str = ""
    base_revision: int = 0

    def given(self) -> bool:
        return self.summary is not None or any((self.page, self.title, self.body, self.base_revision))


def lesson_problem(saving: bool, lesson: KnowledgeLesson) -> str:
    """Why the lesson fields do not fit the chosen status, or an empty string."""

    if not saving:
        return (
            "knowledge_page, knowledge_title, knowledge_summary and knowledge_body are only for saved_to_knowledge."
            if lesson.given()
            else ""
        )
    if not lesson.page.strip() or not lesson.body.strip():
        return "saved_to_knowledge needs knowledge_page (such as team/release-lessons) and knowledge_body."
    return ""


def aar_review_matches_person(review: Any, person_id: str | None) -> bool:
    """Whether ``review`` belongs to the same person's work as ``person_id``."""

    return (person_id or "") == (getattr(review, "person_id", None) or "")


def lookup_pending_aar_review_for_lesson(
    agent: Any,
    *,
    person_id: str | None,
    review_id: str,
    report_id: str,
) -> tuple[Any | None, dict[str, Any] | None]:
    """Look up a pending review eligible to save a lesson for ``person_id``.

    Shared by ``custom_tools.providers.context_memory._save_lesson`` and
    ``custom_agents.call_access_checks._aar_review_extra_ops`` so both check
    missing and already-resolved reviews identically. The person-mismatch check
    stays in ``custom_agents.after_action_report_knowledge.save_review_lesson``
    (using ``aar_review_matches_person``) so the tool path preserves its
    ``event=aar_knowledge_person_mismatch`` warning log with review, report,
    and task ids, while the hook calls ``aar_review_matches_person`` directly.
    """

    tasks = getattr(agent, "task_manager", None)
    runtime = getattr(tasks, "operations_runtime", None) if tasks is not None else None
    if tasks is None or runtime is None:
        return None, None
    aar_coord = getattr(tasks, "after_action_report_coordinator", None)
    if aar_coord is None:
        logging.getLogger(__name__).warning(
            "TaskManager is missing after_action_report_coordinator while looking up pending AAR review. "
            "event=aar_lookup_missing_coordinator review_id=%s report_id=%s",
            review_id,
            report_id,
        )
        return None, None
    review = None
    if review_id:
        review = runtime.run_sync(tasks.after_action_report_coordinator.get_after_action_report_review, review_id, person_id=person_id)
    if review is None and report_id:
        review = runtime.run_sync(
            tasks.after_action_report_coordinator.get_after_action_report_review_by_report_id, report_id, person_id=person_id
        )
    if review is None:
        return None, {
            "error": "AfterActionReport review not found",
            "review_id": review_id or None,
            "report_id": report_id or None,
        }
    if review.status is not AfterActionReportReviewStatus.PENDING_MANAGER_REVIEW:
        return None, {
            "error": f"This review is already resolved ({review.status.value}); a lesson is saved once."
        }
    return review, None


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
    token = raw.strip().strip("[]")
    if "@" in token:
        token = token.rsplit("@", 1)[1]
    if token.startswith("[") and "]" in token:
        return token[1 : token.index("]")].lower()
    if ":" in token and token.count(":") == 1:
        token = token.split(":", 1)[0]
    return token.strip(".,;").lower()


def _is_loopback_host(raw: str) -> bool:
    host = _normalize_host_candidate(raw)
    if not host:
        return False
    if host in LOOPBACK_HOSTS:
        return True
    return bool(re.fullmatch(r"127(?:\.\d{1,3}){0,3}", host))


def _loopback_url(command: str) -> str:
    for match in ANY_URL_RE.finditer(command):
        url = match.group(0)
        parsed = urlparse(url)
        if parsed.hostname and _is_loopback_host(parsed.hostname):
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


def parse_json_string_list(value: Any, *, field_name: str = "paths_json") -> tuple[str, ...]:
    """Parse a JSON-encoded list of strings, shared by SSH bundle tools and the access planner."""

    if not str(value or "").strip():
        return ()
    parsed = json.loads(str(value))
    if not isinstance(parsed, list) or not all(isinstance(item, str) for item in parsed):
        raise ValueError(f"{field_name} must be a JSON list of strings.")
    return tuple(parsed)


def exa_search_input_error(query: Any, num_results: Any) -> str | None:
    """Return the input-validation error preventing ``exa_search`` from reaching the broker, or None."""

    if not str(query or "").strip():
        return "query must not be empty."
    if num_results is not None:
        try:
            in_range = 1 <= num_results <= 100
        except TypeError:
            return "num_results must be between 1 and 100."
        if not in_range:
            return "num_results must be between 1 and 100."
    return None


def normalize_exa_urls(urls: Any) -> list[str]:
    """Return non-empty trimmed URLs for ``exa_get_contents`` (empty stops before the broker)."""

    if not urls or isinstance(urls, (str, bytes, Mapping)):
        return []
    try:
        return [str(url).strip() for url in urls if str(url).strip()]
    except TypeError:
        return []


def brave_web_search_reaches_broker(query: Any, safesearch: Any = "moderate") -> bool:
    """Whether ``brave_web_search_artifact`` arguments pass input checks and reach the broker."""

    return bool(str(query or "").strip()) and safesearch in BRAVE_SAFESEARCH_VALUES


def brave_llm_context_reaches_broker(query: Any, context_threshold_mode: Any = "balanced") -> bool:
    """Whether ``brave_llm_context_artifact`` arguments pass input checks and reach the broker."""

    return bool(str(query or "").strip()) and context_threshold_mode in BRAVE_CONTEXT_THRESHOLD_MODES


def strict_screenshot_viewport_dimension(value: Any, *, field_name: str) -> int:
    """Validate an integer Crawl4AI screenshot viewport dimension in pixels."""

    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{field_name} must be an integer number of pixels")
    if not MIN_SCREENSHOT_VIEWPORT_PX <= value <= MAX_SCREENSHOT_VIEWPORT_PX:
        raise ValueError(
            f"{field_name} must be between {MIN_SCREENSHOT_VIEWPORT_PX} and "
            f"{MAX_SCREENSHOT_VIEWPORT_PX} pixels"
        )
    return value


def parse_screenshot_wait_seconds(wait_seconds: Any) -> float:
    """Validate ``capture_web_screenshot(wait_seconds=...)`` and return the finite delay in seconds."""

    if isinstance(wait_seconds, bool):
        raise ValueError("wait_seconds must be a finite number between 0 and 60")
    try:
        parsed = float(wait_seconds)
    except (TypeError, ValueError) as exc:
        raise ValueError("wait_seconds must be a finite number between 0 and 60") from exc
    if not math.isfinite(parsed) or not 0.0 <= parsed <= 60.0:
        raise ValueError("wait_seconds must be a finite number between 0 and 60")
    return parsed


def screenshot_reaches_broker(
    *,
    url: Any,
    width_px: Any = 1280,
    height_px: Any = 720,
    wait_seconds: Any = 2.0,
    wait_for_images: Any = False,
) -> bool:
    """Whether ``capture_web_screenshot`` arguments pass input checks and reach the broker."""

    try:
        parsed_url = urlparse(str(url or "").strip())
        if (
            parsed_url.scheme not in {"http", "https"}
            or not parsed_url.netloc
            or parsed_url.username is not None
            or parsed_url.password is not None
        ):
            return False
    except ValueError:
        return False
    try:
        strict_screenshot_viewport_dimension(width_px, field_name="width_px")
        strict_screenshot_viewport_dimension(height_px, field_name="height_px")
        parse_screenshot_wait_seconds(wait_seconds)
    except ValueError:
        return False
    return isinstance(wait_for_images, bool)


def normalize_tool_setup_ids(tool_ids: Any) -> list[str]:
    """Deduplicate and trim ``set_up_tools(tool_ids=...)`` entries, returning ``[]`` if unusable."""

    if not tool_ids or isinstance(tool_ids, (str, bytes, Mapping)):
        return []
    try:
        return list(dict.fromkeys(str(item or "").strip() for item in tool_ids if str(item or "").strip()))
    except TypeError:
        return []


def parse_tool_setup_level(level: Any) -> AccessLevel:
    """Validate ``set_up_tools(level=...)`` (empty/None defaults to ``read``)."""

    try:
        return AccessLevel(str(level or "read").strip().lower())
    except ValueError as exc:
        raise ValueError("level is read, write or full.") from exc


__all__ = [
    "ANY_URL_RE",
    "BLOCKED_CREDENTIAL_COMMANDS",
    "BRAVE_CONTEXT_THRESHOLD_MODES",
    "BRAVE_LLM_CONTEXT_PATH",
    "BRAVE_LLM_CONTEXT_URL",
    "BRAVE_SAFESEARCH_VALUES",
    "BRAVE_SEARCH_BASE_URL",
    "BRAVE_WEB_SEARCH_PATH",
    "BRAVE_WEB_SEARCH_URL",
    "CRAWL4AI_CRAWL_PATH",
    "DEFAULT_PYTHON_CODE_PATH",
    "EXA_API_BASE_URL",
    "EXA_CONTENTS_PATH",
    "EXA_CONTENTS_URL",
    "EXA_SEARCH_PATH",
    "EXA_SEARCH_URL",
    "KnowledgeLesson",
    "LOOPBACK_HOSTS",
    "LOOPBACK_NETWORK_COMMANDS",
    "MAX_SCREENSHOT_VIEWPORT_PX",
    "MIN_SCREENSHOT_VIEWPORT_PX",
    "PYTHON_COMMAND_NAMES",
    "PYTHON_ENV_ACTIONS",
    "PYTHON_ENV_UNCONFINED_ACTIONS",
    "PYTHON_RUN_OPTIONS",
    "RISKY_ATTR_CALLS",
    "RISKY_CALL_NAMES",
    "RISKY_IMPORTS",
    "SAFE_SHELL_DEVICE_PATHS",
    "SECRET_LITERAL_PATTERNS",
    "TOOL_SETUP_BROKER_ACTION",
    "TOOL_SETUP_BROKER_PROVIDER",
    "TOOL_SETUP_MAX_TOOLS",
    "URL_TOKEN_RE",
    "aar_review_matches_person",
    "bare_credential_file_name",
    "blocked_credential_command",
    "brave_llm_context_reaches_broker",
    "brave_web_search_reaches_broker",
    "exa_search_input_error",
    "is_python_command_name",
    "is_report_site_kind",
    "lesson_problem",
    "lookup_pending_aar_review_for_lesson",
    "looks_like_shell_path_token",
    "loopback_target",
    "normalize_exa_urls",
    "normalize_python_env_action",
    "normalize_python_env_args",
    "normalize_python_env_packages",
    "normalize_shell_commands",
    "normalize_site_kind",
    "normalize_tool_setup_ids",
    "parse_after_action_report_review_status",
    "parse_bool_arg",
    "parse_json_string_list",
    "parse_python_env_command",
    "parse_screenshot_wait_seconds",
    "parse_tool_setup_level",
    "resolve_python_env_slug",
    "safe_python_env_slug",
    "screenshot_reaches_broker",
    "shell_command_program",
    "strict_screenshot_viewport_dimension",
    "strip_redirection_prefix",
    "validate_shell_command",
]
