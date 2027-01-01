"""Keep what a model turn did when its task waits, so the next turn continues it.

Why: every model turn starts with an empty model conversation
(``UniversalAgent._reset_llm_conversation``); the task's saved history is all a
later turn of the same task knows. A turn that did work (tool calls such as
page edits) and then left its task waiting (for delegated work, a manager
escalation, an answer to a question, a credential form, or a pause at its
tool-call budget) left nothing about that work in the history. The resumed
turn saw only the original request as "Current Request" and started over. On
2026-10-19 a weekly knowledge-base audit on a worker escalated its findings to
the team lead, waited for the reply, and on every resume ran the whole audit
again: four passes for one scheduled occurrence, each able to message the
person again.

What trusted code does instead:

- When a task request's turn ends with the task still open, the turn executor
  saves one history entry on the task (event ``turn_work_before_wait``): the
  tools the turn called (name, a short input preview, whether the call
  worked) and what it sent out (delegations, escalations, questions, a
  held-back final answer).
- A final answer the runtime holds back after the turn decided (an access
  workflow's unfinished steps, pending delegated work, a question or a
  runtime plan) also leaves the task open: the turn executor saves the note
  once the outbox returns the held answer (``ENDED_BY_ANSWER_HELD``), or when
  the outbox stops before the answer went out (it retries an action, or runs
  the task again for recovery; a fault right after a hold ends here). Without
  it the turn that runs again knew neither what was done nor what was
  answered, and could repeat outside operations (project review, 2026-11-16).
- Every later turn of the task shows these entries under "Work already done in
  this task" (context section ``earlier_turn_work``), says the task is
  continuing, and labels the request as started earlier
  (``prompt_context_sanitization.render_current_request_context``).

The previews are short on purpose: they tell the next turn what already
happened, not the full results, and they are stored with the task. The model
already saw these inputs in the turn that made them.
"""

from __future__ import annotations

import json
from pathlib import Path
import re
from typing import Any, Iterable, Mapping, Optional
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from custom_agents.structured_llm_messages import is_worker_result_escalation
from access_catalog.tool_use_unwrap import NameResolver, unwrap_tool_use
from custom_messages.contracts.credentials_v1 import SecureCredentialCollectionRequest
from custom_messages.contracts.task_v1 import Task, TaskHistoryEntry, TaskQuery, entry_written_by_this_task
from custom_messages.enums import MessageMetaType
from ua_kernel.knowledge.sensitive_content import SensitiveContentRules
from ua_kernel.redaction import redact_text

_DEFAULT_SENSITIVE_RULES = SensitiveContentRules()
# Cap whole-text redaction at 8 KiB so worst-case hyphen-heavy inputs stay fast
# in async turn-work recording while still covering large headers and whitespace
# prefixes before slicing to a 160-char preview.
_PREVIEW_WHOLE_TEXT_REDACTION_MAX_CHARS = 8_192

# History entry ``details["event"]`` for a saved turn note.
TURN_WORK_EVENT = "turn_work_before_wait"

# Why the turn ended with its task open (``details["ended_by"]``).
ENDED_BY_WAIT = "waiting"
ENDED_BY_OPEN = "task_still_open"
ENDED_BY_TOOL_LIMIT = "tool_call_limit"
ENDED_BY_ANSWER_HELD = "answer_held"

# Bounds that keep notes and their prompt section small.
MAX_TOOL_CALLS_PER_NOTE = 40
MAX_INPUT_PREVIEW_CHARS = 160
MAX_EXACT_ARTIFACT_PATH_CHARS = 1024
MAX_SENT_PREVIEW_CHARS = 600
MAX_NOTES_SHOWN = 6
# The whole section stays under this; the newest turns are kept. The section is
# pinned (never dropped for context room), so it needs its own bound: six full
# notes could reach about 54,000 characters.
MAX_SECTION_CHARS = 12_000

VERIFICATION_TOOLS = frozenset({"shell", "python_env"})
VERIFICATION_COMMAND_RE = re.compile(
    r"\b(pytest|ruff|mypy|pyright|flake8|unittest|vitest|jest|eslint|"
    r"npm\s+test|pnpm\s+test|yarn\s+test|cargo\s+test|go\s+test|make\s+test)\b",
    re.IGNORECASE,
)


def is_verification_command(command: str) -> bool:
    """Whether ``command`` looks like a test, lint, or typecheck verification invocation."""
    return bool(command and VERIFICATION_COMMAND_RE.search(command))


def _call_is_verification(call: Mapping[str, Any]) -> bool:
    if str(call.get("tool") or "").strip() not in VERIFICATION_TOOLS:
        return False
    raw_commands = call.get("commands")
    if isinstance(raw_commands, list) and raw_commands:
        return any(isinstance(cmd, str) and is_verification_command(cmd) for cmd in raw_commands)
    return is_verification_command(str(call.get("input") or ""))

EARLIER_TURN_WORK_HEADING = "## Work already done in this task"
CONTINUATION_NOTE = (
    "This task started earlier and is continuing; this turn does not start it "
    "over. Earlier turns of this task already did the work listed below, and "
    "their changes are already made. Use the replies and results in the task "
    "history to finish. Repeat a step only when its result is missing, it "
    "failed, or a reply asks for it."
)


_INLINE_SECRET_ENV_RE = re.compile(
    r"""(?i)(?<![A-Za-z0-9_])"""
    r"""([A-Za-z_][A-Za-z0-9_]*(?:KEY|TOKEN|SECRET|PASSWORD|PASSWD|PWD|CREDENTIAL|AUTH|COOKIE|PRIVATE|APIKEY)[A-Za-z0-9_]*)"""
    r"""\s*=\s*(?:"[^"\n]*"|'[^'\n]*'|[^\s"'`;&|]+)"""
)
_AUTH_HEADER_RE = re.compile(r"(?i)\b(Bearer|Basic)\s+[A-Za-z0-9._~+/=-]{8,}")
_URL_CREDENTIAL_RE = re.compile(r"(?i)(https?://[^/\s:@]+):([^/\s@]+)@")
_CAMEL_SPLIT_RE = re.compile(r"([a-z0-9])([A-Z])")
_PARAM_TOKEN_SPLIT_RE = re.compile(r"[^a-z0-9]+")
_SENSITIVE_PARAM_TOKENS = frozenset(
    {
        "token",
        "key",
        "apikey",
        "secret",
        "password",
        "passwd",
        "pwd",
        "auth",
        "sig",
        "signature",
        "session",
        "sessionid",
        "cookie",
        "credential",
        "credentials",
        "bearer",
        "jwt",
        "code",
        "sas",
    }
)
_SENSITIVE_PARAM_SUFFIXES = (
    "token",
    "secret",
    "password",
    "passwd",
    "signature",
    "apikey",
    "sessionid",
    "authkey",
    "accesskey",
    "privatekey",
    "key",
)
# Exact fn:web_research function names from ua_definitions/access/tools/functions.yaml.
RESEARCH_TOOL_NAMES = frozenset(
    {
        "exa_search",
        "exa_get_contents",
        "brave_web_search_artifact",
        "brave_llm_context_artifact",
        "capture_web_screenshot",
        "searxng",
        "web_artifact_inspect",
    }
)
RESEARCH_TOOL_PREFIXES = ("crawl4ai_",)


def is_research_tool_name(name: str) -> bool:
    """Whether ``name`` is a real web-research catalog tool or Crawl4AI MCP tool."""
    clean = str(name or "").strip()
    return clean in RESEARCH_TOOL_NAMES or clean.startswith(RESEARCH_TOOL_PREFIXES)


def _is_sensitive_query_param(name: str) -> bool:
    raw = str(name or "").strip()
    if not raw:
        return False
    split_camel = _CAMEL_SPLIT_RE.sub(r"\1_\2", raw).lower()
    tokens = [tok for tok in _PARAM_TOKEN_SPLIT_RE.split(split_camel) if tok]
    if any(tok in _SENSITIVE_PARAM_TOKENS for tok in tokens):
        return True
    compact = "".join(tokens)
    return any(compact.endswith(suffix) for suffix in _SENSITIVE_PARAM_SUFFIXES)


def redact_coding_text(value: str) -> str:
    """Redact known token formats, inline secret env assignments, auth headers, and URL passwords."""
    text = redact_text(str(value or ""))
    text = _INLINE_SECRET_ENV_RE.sub(r"\1=[REDACTED]", text)
    text = _AUTH_HEADER_RE.sub(r"\1 [REDACTED]", text)
    text = _URL_CREDENTIAL_RE.sub(r"\1:[REDACTED]@", text)
    return text


def sanitize_research_url(raw_url: str, *, max_chars: int = 180) -> Optional[str]:
    """Validate and sanitize an http(s) research URL, stripping credentials and redacting secret query params."""
    cleaned = str(raw_url or "").strip()
    if not cleaned:
        return None
    if any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in cleaned):
        return None
    try:
        parsed = urlsplit(cleaned)
    except ValueError:
        return None
    scheme = (parsed.scheme or "").lower()
    if scheme not in {"http", "https"}:
        return None
    hostname = parsed.hostname
    if not hostname:
        return None
    try:
        port = parsed.port
    except ValueError:
        return None
    host_part = f"[{hostname}]" if ":" in hostname else hostname
    netloc = f"{host_part}:{port}" if port is not None else host_part

    safe_path = redact_text(parsed.path or "")
    redacted_query = ""
    if parsed.query:
        pairs = parse_qsl(parsed.query, keep_blank_values=True)
        safe_pairs: list[tuple[str, str]] = []
        for key, val in pairs:
            if _is_sensitive_query_param(key) or redact_coding_text(val) != val:
                safe_pairs.append((key, "REDACTED"))
            else:
                safe_pairs.append((key, val))
        redacted_query = urlencode(safe_pairs, doseq=True)

    fragment = parsed.fragment
    if fragment and (redact_coding_text(fragment) != fragment or "=" in fragment):
        fragment = ""

    rebuilt = urlunsplit((scheme, netloc, safe_path, redacted_query, fragment))
    rebuilt = redact_text(rebuilt)
    if len(rebuilt) > max_chars:
        rebuilt = rebuilt[: max_chars - 1] + "…"
    return rebuilt


def classify_python_env_path(
    raw_path: str,
    *,
    env_name: str = "",
) -> tuple[Optional[str], Optional[str]]:
    """Classify a ``python_env`` write path as ``(workspace_rel_path, env_scoped_path)``.

    Rejects empty strings, NUL bytes, backslashes, ``..`` segments, and
    absolute paths so callers in ``turn_work_notes`` and ``coding_brief``
    enforce identical path validation.
    """
    cleaned = str(raw_path or "").strip()
    if not cleaned or "\x00" in cleaned or "\\" in cleaned:
        return None, None
    path_obj = Path(cleaned)
    if path_obj.is_absolute() or cleaned.startswith("/") or ".." in path_obj.parts:
        return None, None
    clean_env = str(env_name or "").strip()
    if (
        clean_env
        and "\x00" not in clean_env
        and "/" not in clean_env
        and "\\" not in clean_env
        and ".." not in clean_env
    ):
        return f"python_envs/{clean_env}/{cleaned.lstrip('/')}", None
    return None, cleaned


def _drop_trailing_partial_token(text: str) -> str:
    """Drop a trailing token that may have been cut mid-secret by a prefix slice."""
    if not text or text[-1].isspace():
        return text
    for idx in range(len(text) - 1, -1, -1):
        if text[idx].isspace() or text[idx] in ",;|&\"'":
            return text[:idx]
    return text


def _preview(
    value: Any,
    max_chars: int,
    *,
    rules: Optional[SensitiveContentRules] = None,
) -> str:
    if max_chars <= 0:
        return ""
    if isinstance(value, str):
        raw_text = value
    else:
        try:
            raw_text = json.dumps(value, ensure_ascii=False, default=str, sort_keys=True)
        except (TypeError, ValueError):
            raw_text = str(value)
    # Redact the full text up to 8 KiB; when slicing a larger payload, drop any
    # trailing partial token so a cut secret cannot slip into the visible
    # preview after earlier redactions shrink the prefix.
    if len(raw_text) > _PREVIEW_WHOLE_TEXT_REDACTION_MAX_CHARS:
        raw_window = raw_text[:_PREVIEW_WHOLE_TEXT_REDACTION_MAX_CHARS]
        if not raw_text[_PREVIEW_WHOLE_TEXT_REDACTION_MAX_CHARS].isspace():
            raw_window = _drop_trailing_partial_token(raw_window)
    else:
        raw_window = raw_text
    normalized = " ".join(raw_window.split())
    active_rules = rules if isinstance(rules, SensitiveContentRules) else _DEFAULT_SENSITIVE_RULES
    redacted_coding = redact_coding_text(normalized)
    text, _ = active_rules.redact(redacted_coding)
    return text if len(text) <= max_chars else text[: max_chars - 1] + "…"


def _walk_blocks(value: Any) -> Iterable[Mapping[str, Any]]:
    """Every content block in Strands messages, in order (nested content too)."""

    if isinstance(value, Mapping):
        yield value
        for child in value.values():
            yield from _walk_blocks(child)
    elif isinstance(value, list):
        for child in value:
            yield from _walk_blocks(child)


def tool_calls_from_messages(
    messages: Iterable[Any],
    *,
    exclude_tool_names: Iterable[str] = (),
    resolve_name: Optional[NameResolver] = None,
    rules: Optional[SensitiveContentRules] = None,
) -> list[dict[str, Any]]:
    """The tools a turn called, in order: name, input preview and result status.

    ``exclude_tool_names`` drops the structured-output tool that carries the
    turn's decision; it is the turn's answer, not work. A call with no result
    (the turn stopped first) has status ``no_result``.
    """

    excluded = set(exclude_tool_names)
    calls: list[dict[str, Any]] = []
    by_id: dict[str, dict[str, Any]] = {}
    for block in _walk_blocks(list(messages)):
        tool_use = block.get("toolUse")
        if isinstance(tool_use, Mapping):
            call = _tool_call(tool_use, excluded, resolve_name=resolve_name, rules=rules)
            if call is not None:
                calls.append(call)
                if tool_use.get("toolUseId"):
                    by_id[str(tool_use["toolUseId"])] = call
        else:
            _apply_result(block.get("toolResult"), by_id, rules=rules)
    return calls


def _sanitize_short(value: Any, max_chars: int = 240) -> str:
    text = " ".join(str(value or "").split())
    return text if len(text) <= max_chars else text[: max_chars - 1] + "…"


def _capture_call_metadata(
    name: str,
    tool_input: Any,
    *,
    rules: Optional[SensitiveContentRules] = None,
) -> dict[str, Any]:
    """Capture bounded structured path/command/work_dir fields before input preview truncation."""
    if not isinstance(tool_input, Mapping):
        return {}
    meta: dict[str, Any] = {}
    if name == "file_write":
        raw_path = tool_input.get("path") or tool_input.get("file_path")
        if isinstance(raw_path, str) and raw_path.strip():
            meta["paths"] = [_sanitize_short(raw_path, 240)]
    elif name == "file_move":
        raw_dest = tool_input.get("destination") or tool_input.get("dest") or tool_input.get("target_path")
        if isinstance(raw_dest, str) and raw_dest.strip():
            meta["paths"] = [_sanitize_short(raw_dest, 240)]
    elif name == "python_env":
        action = _sanitize_short(tool_input.get("action"), 32).lower()
        if action:
            meta["action"] = action
        raw_env = tool_input.get("env_name")
        if isinstance(raw_env, str) and raw_env.strip():
            meta["env_name"] = _sanitize_short(raw_env, 80)
        if action == "write_file":
            raw_path = tool_input.get("path")
            if isinstance(raw_path, str) and raw_path.strip():
                meta["paths"] = [_sanitize_short(raw_path, 240)]
        raw_cmd = tool_input.get("command")
        if isinstance(raw_cmd, str) and raw_cmd.strip():
            meta["commands"] = [_preview(raw_cmd, MAX_INPUT_PREVIEW_CHARS, rules=rules)]
        elif action == "run" and isinstance(tool_input.get("path"), str) and str(tool_input.get("path")).strip():
            meta["commands"] = [_preview(str(tool_input.get("path")), MAX_INPUT_PREVIEW_CHARS, rules=rules)]
    elif name == "shell":
        commands: list[str] = []
        work_dirs: list[str] = []
        raw_wd = tool_input.get("work_dir")
        if isinstance(raw_wd, str) and raw_wd.strip():
            work_dirs.append(_sanitize_short(raw_wd, 240))
        raw_cmd = tool_input.get("command")
        if isinstance(raw_cmd, str) and raw_cmd.strip():
            commands.append(_preview(raw_cmd, MAX_INPUT_PREVIEW_CHARS, rules=rules))
        elif isinstance(raw_cmd, list):
            for item in raw_cmd:
                if isinstance(item, str) and item.strip():
                    if len(commands) < 4:
                        commands.append(_preview(item, MAX_INPUT_PREVIEW_CHARS, rules=rules))
                elif isinstance(item, Mapping):
                    sub_cmd = item.get("command")
                    if isinstance(sub_cmd, str) and sub_cmd.strip() and len(commands) < 4:
                        commands.append(_preview(sub_cmd, MAX_INPUT_PREVIEW_CHARS, rules=rules))
                    sub_wd = item.get("work_dir")
                    if isinstance(sub_wd, str) and sub_wd.strip():
                        clean_wd = _sanitize_short(sub_wd, 240)
                        if clean_wd not in work_dirs and len(work_dirs) < 4:
                            work_dirs.append(clean_wd)
        if commands:
            meta["commands"] = commands
        if work_dirs:
            meta["work_dirs"] = work_dirs
    elif is_research_tool_name(name):
        urls: list[str] = []
        raw_url = tool_input.get("url") or tool_input.get("target_url")
        if isinstance(raw_url, str):
            safe_u = sanitize_research_url(raw_url)
            if safe_u:
                urls.append(safe_u)
        raw_urls = tool_input.get("urls")
        if isinstance(raw_urls, list):
            for item in raw_urls:
                if isinstance(item, str) and len(urls) < 4:
                    safe_u = sanitize_research_url(item)
                    if safe_u and safe_u not in urls:
                        urls.append(safe_u)
        if urls:
            meta["urls"] = urls
        raw_query = tool_input.get("query") or tool_input.get("q") or tool_input.get("search_query")
        if isinstance(raw_query, str) and raw_query.strip():
            meta["query"] = _preview(raw_query, MAX_INPUT_PREVIEW_CHARS, rules=rules)
        artifact_ids: list[str] = []
        raw_aid = tool_input.get("artifact_id")
        if isinstance(raw_aid, str) and raw_aid.strip():
            artifact_ids.append(_sanitize_short(raw_aid, 120))
        if artifact_ids:
            meta["artifact_ids"] = artifact_ids
    return meta


def _exact_printable_path(raw: str) -> Optional[str]:
    """Return a single-line printable path up to MAX_EXACT_ARTIFACT_PATH_CHARS, or None (never truncating)."""
    cleaned = str(raw or "").strip()
    if not cleaned or len(cleaned) > MAX_EXACT_ARTIFACT_PATH_CHARS or not cleaned.isprintable():
        return None
    if any(ch in cleaned for ch in ("\r", "\n", "\t", "\x85", "\u2028", "\u2029")):
        return None
    return cleaned


def _sanitize_research_tool_input(value: Any) -> Any:
    """Recursively sanitize URL strings inside research tool inputs before previewing."""
    if isinstance(value, str):
        stripped = value.strip()
        if stripped.lower().startswith(("http://", "https://")):
            return sanitize_research_url(stripped, max_chars=240) or "[REDACTED_URL]"
        return value
    if isinstance(value, Mapping):
        sanitized: dict[Any, Any] = {}
        for key, item in value.items():
            if str(key or "").strip().lower() in {"url", "target_url"} and isinstance(item, str):
                sanitized[key] = sanitize_research_url(item, max_chars=240) or "[REDACTED_URL]"
            elif str(key or "").strip().lower() == "urls" and isinstance(item, list):
                sanitized[key] = [
                    (sanitize_research_url(u, max_chars=240) or "[REDACTED_URL]")
                    if isinstance(u, str)
                    else _sanitize_research_tool_input(u)
                    for u in item
                ]
            else:
                sanitized[key] = _sanitize_research_tool_input(item)
        return sanitized
    if isinstance(value, list):
        return [_sanitize_research_tool_input(item) for item in value]
    return value


def _tool_call(
    tool_use: Mapping[str, Any],
    excluded: set[str],
    *,
    resolve_name: Optional[NameResolver] = None,
    rules: Optional[SensitiveContentRules] = None,
) -> Optional[dict[str, Any]]:
    unwrapped = unwrap_tool_use(tool_use, resolve_name=resolve_name)
    if unwrapped.unwrapped and unwrapped.name:
        name = unwrapped.name
        tool_input = unwrapped.inputs
    else:
        name = str(tool_use.get("name") or "")
        tool_input = tool_use.get("input")
    if not name or name in excluded:
        return None
    preview_input = _sanitize_research_tool_input(tool_input) if is_research_tool_name(name) else tool_input
    call: dict[str, Any] = {
        "tool": name,
        "input": _preview(preview_input, MAX_INPUT_PREVIEW_CHARS, rules=rules),
        "status": "no_result",
    }
    call.update(_capture_call_metadata(name, tool_input, rules=rules))
    return call


def _apply_result(
    tool_result: Any,
    by_id: dict[str, dict[str, Any]],
    *,
    rules: Optional[SensitiveContentRules] = None,
) -> None:
    if not isinstance(tool_result, Mapping):
        return
    call = by_id.get(str(tool_result.get("toolUseId") or ""))
    if call is not None:
        call["status"] = str(tool_result.get("status") or "unknown")
        tool_name = str(call.get("tool") or "")
        if tool_name in {"shell", "python_env"}:
            preview = _extract_shell_result_preview(tool_result, tool_name=tool_name, rules=rules)
            if preview:
                call["result_preview"] = preview
        elif is_research_tool_name(tool_name):
            extracted_aids, extracted_paths = _extract_research_result_metadata(tool_result)
            if extracted_aids:
                existing_aids = list(call.get("artifact_ids") or [])
                for aid in extracted_aids:
                    if aid not in existing_aids and len(existing_aids) < 4:
                        existing_aids.append(aid)
                call["artifact_ids"] = existing_aids
            if extracted_paths:
                existing_paths = list(call.get("artifact_paths") or [])
                for path_item in extracted_paths:
                    if path_item not in existing_paths and len(existing_paths) < 4:
                        existing_paths.append(path_item)
                call["artifact_paths"] = existing_paths


def _extract_research_result_metadata(tool_result: Mapping[str, Any]) -> tuple[list[str], list[str]]:
    """Extract bounded artifact IDs and inspectable paths returned by web/research artifact tools."""
    found_ids: list[str] = []
    found_paths: list[str] = []
    content = tool_result.get("content")
    if not isinstance(content, list):
        return found_ids, found_paths
    for item in content:
        if not isinstance(item, Mapping):
            continue
        parsed: Optional[Mapping[str, Any]] = None
        if isinstance(item.get("json"), Mapping):
            parsed = item["json"]
        elif isinstance(item.get("text"), str):
            raw_text = item["text"].strip()
            if raw_text.startswith("{"):
                try:
                    loaded = json.loads(raw_text)
                except (json.JSONDecodeError, ValueError):
                    loaded = None
                if isinstance(loaded, Mapping):
                    parsed = loaded
        if parsed is None:
            continue
        raw_aid = parsed.get("artifact_id")
        if isinstance(raw_aid, str) and raw_aid.strip():
            clean_aid = _sanitize_short(raw_aid, 120)
            if clean_aid and clean_aid not in found_ids and len(found_ids) < 4:
                found_ids.append(clean_aid)
        files = parsed.get("files") if isinstance(parsed.get("files"), Mapping) else None
        candidate_path: Optional[str] = None
        if files is not None:
            for key in ("markdown", "manifest", "normalized_json"):
                val = files.get(key)
                if isinstance(val, str) and val.strip():
                    candidate_path = val.strip()
                    break
        if not candidate_path:
            for key in ("path", "artifact_dir"):
                val = parsed.get(key)
                if isinstance(val, str) and val.strip():
                    candidate_path = val.strip()
                    break
        if candidate_path:
            clean_path = _exact_printable_path(candidate_path)
            if clean_path and clean_path not in found_paths and len(found_paths) < 4:
                found_paths.append(clean_path)
    return found_ids, found_paths


def _last_non_empty_line(text: str) -> str:
    for line in reversed(str(text or "").splitlines()):
        stripped = line.strip()
        if stripped:
            return stripped
    return ""


def _parse_shell_command_block(
    raw: str,
    *,
    rules: Optional[SensitiveContentRules] = None,
) -> Optional[tuple[Optional[int], str]]:
    """Parse one per-command block formatted by ``non_interactive_shell._format_tool_content``."""
    if "Exit Code:" not in raw or ("Output:" not in raw and "Error:" not in raw):
        return None
    exit_code: Optional[int] = None
    for line in raw.splitlines():
        if line.startswith("Exit Code:"):
            raw_code = line.split(":", 1)[1].strip()
            try:
                exit_code = int(raw_code)
            except ValueError:
                exit_code = None
            break

    output_text = ""
    error_text = ""
    out_marker = "\nOutput:"
    err_marker = "\nError:"
    sandbox_marker = "\nSandbox:"
    out_idx = raw.find(out_marker)
    err_idx = raw.find(err_marker, out_idx + len(out_marker) if out_idx != -1 else 0)
    if out_idx != -1:
        out_start = out_idx + len(out_marker)
        out_end = err_idx if err_idx != -1 else len(raw)
        output_text = raw[out_start:out_end]
    if err_idx != -1:
        err_start = err_idx + len(err_marker)
        sb_idx = raw.find(sandbox_marker, err_start)
        error_text = raw[err_start : sb_idx if sb_idx != -1 else len(raw)]

    summary_line = _last_non_empty_line(output_text) or _last_non_empty_line(error_text)
    if exit_code is not None:
        rendered = f"exit {exit_code}: {summary_line}" if summary_line else f"exit {exit_code}"
    else:
        rendered = summary_line
    return exit_code, _preview(rendered, MAX_INPUT_PREVIEW_CHARS, rules=rules) if rendered else ""


def _extract_python_env_result_preview(
    texts: list[str],
    *,
    rules: Optional[SensitiveContentRules] = None,
) -> str:
    for raw in reversed(texts):
        stripped = raw.strip()
        if not stripped.startswith("{"):
            continue
        try:
            parsed = json.loads(stripped)
        except (json.JSONDecodeError, ValueError):
            continue
        if not isinstance(parsed, Mapping):
            continue
        cmd_res = parsed.get("command_result")
        if not isinstance(cmd_res, Mapping):
            continue
        raw_code = cmd_res.get("exit_code")
        summary_line = _last_non_empty_line(str(cmd_res.get("output") or "")) or _last_non_empty_line(
            str(cmd_res.get("error") or "")
        )
        if raw_code is not None:
            rendered = f"exit {raw_code}: {summary_line}" if summary_line else f"exit {raw_code}"
        else:
            rendered = summary_line
        if rendered:
            return _preview(rendered, MAX_INPUT_PREVIEW_CHARS, rules=rules)
    return ""


def _extract_shell_result_preview(
    tool_result: Mapping[str, Any],
    *,
    tool_name: str = "shell",
    rules: Optional[SensitiveContentRules] = None,
) -> str:
    """Capture a single-line bounded outcome preview for shell/python_env calls."""
    content = tool_result.get("content")
    if not isinstance(content, list):
        return ""
    texts = [
        block["text"]
        for block in content
        if isinstance(block, Mapping) and isinstance(block.get("text"), str) and block["text"].strip()
    ]
    if not texts:
        return ""

    if tool_name == "python_env":
        py_preview = _extract_python_env_result_preview(texts, rules=rules)
        if py_preview:
            return py_preview

    parsed_blocks: list[tuple[Optional[int], str]] = []
    for raw in texts:
        parsed = _parse_shell_command_block(raw, rules=rules)
        if parsed is not None and parsed[1]:
            parsed_blocks.append(parsed)
    if parsed_blocks:
        failing = [item for item in parsed_blocks if item[0] not in (None, 0)]
        chosen = failing[-1] if failing else parsed_blocks[-1]
        return chosen[1]

    for raw in reversed(texts):
        if raw.lstrip().startswith("Execution Summary:"):
            continue
        line = _last_non_empty_line(raw)
        if line:
            return _preview(line, MAX_INPUT_PREVIEW_CHARS, rules=rules)
    return ""


def _action_content(action: Any) -> Any:
    """The message an action sends, for the action types that may wait."""

    action_type = getattr(action, "action_type", None)
    if action_type == "task_query":
        return getattr(action, "task_query", None)
    if action_type == "secure_credential_collection_request":
        return getattr(action, "secure_credential_collection_request", None)
    if action_type == "signup_automation_request":
        return getattr(action, "signup_automation_request", None)
    return None


def is_mediation_turn_action(action: Any) -> bool:
    """Whether ``action`` is a 1-turn lead mediation action (relay, coordination answer, or wait-link, C14)."""

    content = _action_content(action)
    if not isinstance(content, TaskQuery):
        return False
    return bool(
        (content.relay_question_label and content.relay_question_label.strip())
        or (content.answer_from_subtask and content.answer_from_subtask.strip())
        or (content.wait_for_subtask and content.wait_for_subtask.strip())
    )


def action_starts_wait(action: Any) -> bool:
    """Whether the action sends something the task then waits for.

    A delegation (and a manager escalation, which is a delegation to the team
    lead), a question to the requester, a credential form or signup request.
    A worker's report (``worker_result``) gets no reply, so it does not wait
    (``custom_agents.worker_result_reports``). Lead mediation actions (relay,
    ``answer_from_subtask``, ``wait_for_subtask``) finish the escalation task in
    code and own their durable wait in ``WorkLedger``, so they do not hold the
    escalation task open (C14).
    """

    if getattr(action, "action_type", None) == "delegate_task":
        return not is_worker_result_escalation(action)
    if is_mediation_turn_action(action):
        return False
    content = _action_content(action)
    if isinstance(content, TaskQuery):
        return content.query_type == MessageMetaType.REQUEST
    if isinstance(content, SecureCredentialCollectionRequest):
        return content.request_type == MessageMetaType.REQUEST
    request_type = getattr(content, "request_type", None)
    return request_type == MessageMetaType.REQUEST


def decision_starts_wait(decision: Any) -> bool:
    """Whether the turn's decision makes its task wait for something it sent."""

    return any(action_starts_wait(action) for action in getattr(decision, "actions", None) or [])


def decision_finishes_task(decision: Any) -> bool:
    """Whether the decision ends with the task's own final answer (or a terminal mediation action, C14)."""

    actions = list(getattr(decision, "actions", None) or [])
    if not actions:
        return False
    last = actions[-1]
    return getattr(last, "action_type", None) == "task_response" or is_mediation_turn_action(last)


def leaves_task_open(decision: Any) -> bool:
    """A turn that waits, or ends without a final answer, leaves its task open.

    A final answer sent with a wait is held back until the wait ends
    (``turn_action_outbox_runtime._defer_terminal_task_response_for_pending_parent_work``),
    so such a turn leaves the task open as well. A final answer alone can
    still be held back by the outbox; that is known only after it ran
    (``ENDED_BY_ANSWER_HELD``).
    """

    return decision_starts_wait(decision) or not decision_finishes_task(decision)


def sent_items(
    decision: Any,
    *,
    rules: Optional[SensitiveContentRules] = None,
) -> list[str]:
    """Short descriptions of what the turn sent out, for the next turn."""

    described = (_describe_sent(action, rules=rules) for action in getattr(decision, "actions", None) or [])
    return [item for item in described if item]


def _describe_sent(
    action: Any,
    *,
    rules: Optional[SensitiveContentRules] = None,
) -> Optional[str]:
    action_type = getattr(action, "action_type", None)
    if action_type == "delegate_task":
        return _describe_delegation(action, rules=rules)
    if action_type == "task_response":
        answer = getattr(getattr(action, "task", None), "answer", None)
        answer_text = getattr(answer, "answer", answer) if answer is not None else ""
        return "final answer, held back and not sent: " + _preview(
            answer_text or "", MAX_SENT_PREVIEW_CHARS, rules=rules
        )
    content = _action_content(action)
    if isinstance(content, TaskQuery) and content.query_type == MessageMetaType.REQUEST:
        return f"question to the requester: {_preview(content.message, MAX_SENT_PREVIEW_CHARS, rules=rules)}"
    if content is not None and action_starts_wait(action):
        return f"{action_type} request"
    return None


def _describe_delegation(
    action: Any,
    *,
    rules: Optional[SensitiveContentRules] = None,
) -> str:
    escalation = getattr(action, "manager_escalation", None)
    target = getattr(action, "target_agent_name", None) or getattr(action, "target_named_agent_type", None)
    if is_worker_result_escalation(action):
        kind = f"report (worker_result, no reply expected) to {target}"
    elif escalation is not None:
        kind = f"manager escalation ({escalation.escalation_type}) to {target}"
    else:
        kind = f"delegated task to {target}"
    statement = getattr(getattr(action, "task", None), "problem_statement", "") or ""
    return f"{kind}: {_preview(statement, MAX_SENT_PREVIEW_CHARS, rules=rules)}"


def note_details(
    *,
    tool_calls: list[dict[str, Any]],
    sent: list[str],
    started_wait: bool,
    ended_by: str,
) -> dict[str, Any]:
    """The ``details`` of a saved note; tool calls past the bound are counted."""

    shown = tool_calls[:MAX_TOOL_CALLS_PER_NOTE]
    overflow = tool_calls[MAX_TOOL_CALLS_PER_NOTE:]
    details: dict[str, Any] = {
        "event": TURN_WORK_EVENT,
        "started_wait": started_wait,
        "ended_by": ended_by,
        "tool_calls": shown,
        "tool_calls_not_shown": len(overflow),
        "sent": sent,
    }
    if overflow:
        trailing_verifications = [call for call in overflow if _call_is_verification(call)][-2:]
        if trailing_verifications:
            details["recent_verifications"] = trailing_verifications
        trailing_paths: list[str] = []
        trailing_py_env_paths: list[str] = []
        trailing_work_dirs: list[str] = []
        for call in overflow:
            tool_name = str(call.get("tool") or "").strip()
            if str(call.get("status") or "") != "error":
                if tool_name == "python_env":
                    env_name = str(call.get("env_name") or "").strip()
                    for p in call.get("paths") or ():
                        if not isinstance(p, str) or not p.strip():
                            continue
                        ws_path, env_path = classify_python_env_path(p, env_name=env_name)
                        if ws_path and ws_path not in trailing_paths:
                            trailing_paths.append(ws_path)
                        elif env_path and env_path not in trailing_py_env_paths:
                            trailing_py_env_paths.append(env_path)
                else:
                    for p in call.get("paths") or ():
                        if isinstance(p, str) and p not in trailing_paths:
                            trailing_paths.append(p)
            if tool_name != "python_env":
                for wd in call.get("work_dirs") or ():
                    if isinstance(wd, str) and wd not in trailing_work_dirs:
                        trailing_work_dirs.append(wd)
        if trailing_paths:
            details["trailing_edited_paths"] = trailing_paths[-12:]
        if trailing_py_env_paths:
            details["trailing_python_env_paths"] = trailing_py_env_paths[-12:]
        if trailing_work_dirs:
            details["trailing_work_dirs"] = trailing_work_dirs[-4:]
    return details


def note_summary(details: Mapping[str, Any]) -> str:
    """The one-line history summary of a saved note."""

    count = len(details.get("tool_calls") or []) + int(details.get("tool_calls_not_shown") or 0)
    sent = details.get("sent") or []
    ending = {
        ENDED_BY_WAIT: "then waited",
        ENDED_BY_TOOL_LIMIT: "then paused at its tool-call budget",
        ENDED_BY_ANSWER_HELD: "then gave a final answer that was held back",
    }.get(str(details.get("ended_by")), "and left the task open")
    return f"Turn called {count} tool(s), sent {len(sent)} message(s), {ending}."


def is_turn_work_note(entry: TaskHistoryEntry) -> bool:
    # High-importance child history is copied into its parent. It remains
    # useful history, but cannot become this task's own turns or wait count.
    return entry_written_by_this_task(entry, events=TURN_WORK_EVENT)


def turn_work_notes(task: Optional[Task]) -> list[TaskHistoryEntry]:
    """The task's saved turn notes, oldest first."""

    if task is None:
        return []
    return [entry for entry in task.execution_history or [] if is_turn_work_note(entry)]


def render_earlier_turn_work(notes: list[TaskHistoryEntry]) -> str:
    """The prompt section for a task's saved turn notes ("" when there are none)."""

    if not notes:
        return ""
    blocks: list[str] = []
    used = len(EARLIER_TURN_WORK_HEADING) + len(CONTINUATION_NOTE)
    # Newest first, so a bound drops the oldest turns.
    for number in range(len(notes), max(0, len(notes) - MAX_NOTES_SHOWN), -1):
        block = _render_note(number, notes[number - 1])
        if blocks and used + len(block) > MAX_SECTION_CHARS:
            break
        blocks.append(block[:MAX_SECTION_CHARS])
        used += len(block)
    lines = [EARLIER_TURN_WORK_HEADING, CONTINUATION_NOTE]
    omitted = len(notes) - len(blocks)
    if omitted > 0:
        lines.append(f"({omitted} older turn(s) not shown.)")
    lines.extend(reversed(blocks))
    return "\n".join(lines)


def _render_note(number: int, entry: TaskHistoryEntry) -> str:
    details = entry.details or {}
    lines = ["", f"### Turn {number} (ended {entry.timestamp}): {note_summary(details)}"]
    for call in details.get("tool_calls") or []:
        lines.append(f"- called `{call.get('tool')}` ({call.get('status')}): {call.get('input')}")
    hidden = int(details.get("tool_calls_not_shown") or 0)
    if hidden:
        lines.append(f"- and {hidden} more tool call(s)")
    for item in details.get("sent") or []:
        lines.append(f"- sent {item}")
    return "\n".join(lines)


__all__ = [
    "CONTINUATION_NOTE",
    "EARLIER_TURN_WORK_HEADING",
    "ENDED_BY_ANSWER_HELD",
    "ENDED_BY_OPEN",
    "ENDED_BY_TOOL_LIMIT",
    "ENDED_BY_WAIT",
    "TURN_WORK_EVENT",
    "VERIFICATION_COMMAND_RE",
    "VERIFICATION_TOOLS",
    "action_starts_wait",
    "decision_finishes_task",
    "decision_starts_wait",
    "is_turn_work_note",
    "is_verification_command",
    "leaves_task_open",
    "note_details",
    "note_summary",
    "render_earlier_turn_work",
    "sent_items",
    "tool_calls_from_messages",
    "turn_work_notes",
]
