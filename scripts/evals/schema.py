"""Versioned JSON schema, allowlisted settings snapshot, and redaction for agent evals."""

from __future__ import annotations

from collections.abc import Iterable
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile

from pydantic import BaseModel, ConfigDict, Field, model_validator

from runtime_settings.tool_presentation_contract import DEFAULT_TOOL_PRESENTATION
from ua_kernel.knowledge.sensitive_content import SensitiveContentRules

SCHEMA_VERSION = 1
TASK_SUITE_VERSION = "1.0.0"

MODE_REPLAY = "replay"
MODE_LIVE = "live"
VALID_MODES = frozenset({MODE_REPLAY, MODE_LIVE})

OUTCOME_PASSED = "passed"
OUTCOME_FAILED = "failed"
OUTCOME_ERROR = "error"
OUTCOME_BUDGET_EXCEEDED = "budget_exceeded"
VALID_OUTCOMES = frozenset({OUTCOME_PASSED, OUTCOME_FAILED, OUTCOME_ERROR, OUTCOME_BUDGET_EXCEEDED})

_SENSITIVE_RULES = SensitiveContentRules()
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_SHORT_BEARER_RE = re.compile(r"(?i)\b(bearer\s+)([^\s\"'<>]{8,})")
_ASSIGNED_SECRET_RE = re.compile(
    r"(?i)\b(api[_-]?key|access[_-]?key|secret[_-]?key|auth[_-]?token|access[_-]?token|"
    r"refresh[_-]?token|client[_-]?secret|password|passwd|pwd|secret|token)\b"
    r"([\"']?\s*[:=]\s*[\"']?)(?!\[REDACTED\])([^\s\"'`,;]{6,})"
)
_ANY_URI_RE = re.compile(r"\b[a-z][a-z0-9+.-]{1,20}://[^\s\"'<>]+", re.IGNORECASE)
_EMAIL_RE = re.compile(r"(?<![\w.%+:/-])[A-Za-z0-9._%+-]+@(?:[A-Za-z0-9-]+\.)+[A-Za-z]{2,}\b")
_PHONE_RE = re.compile(r"(?<![\w.+/-])(?:\+[1-9][\d ().-]{8,18}\d|\(\d{3}\)\s*\d{3}[ .-]\d{4}|\b\d{3}-\d{3}-\d{4}\b)")
_HOME_PATH_RE = re.compile(
    r"(?<![\w.-])(?:/root(?:/[^\s\"'<>]*)?|(?:/home/|/Users/|[A-Za-z]:\\+Users\\+)[A-Za-z0-9._-]+(?:[/\\][^\s\"'<>]*)?)"
)
_IPV4_RE = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}(?::\d{1,5})?\b")
_IPV6_RE = re.compile(
    r"(?<![\w:])(?:\[(?:[0-9a-f]{0,4}:){2,7}[0-9a-f]{0,4}(?:%[\w.-]+)?\](?::\d{1,5})?|"
    r"(?:[0-9a-f]{1,4}:){3,7}[0-9a-f]{1,4}(?:%[\w.-]+)?|"
    r"(?:[0-9a-f]{1,4}:){1,6}:[0-9a-f]{0,4}(?::[0-9a-f]{1,4}){0,5}(?:%[\w.-]+)?|"
    r"::(?:[0-9a-f]{1,4}(?::[0-9a-f]{1,4}){0,6})?(?:%[\w.-]+)?)(?![\w:])",
    re.IGNORECASE,
)
_HOST_PORT_RE = re.compile(r"\b(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+[a-z]{2,}:\d{1,5}\b", re.IGNORECASE)
_NAMED_HOST_RE = re.compile(
    r"(?i)\b(host|server|endpoint|proxy)\s+"
    r"([a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?(?:\.[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?)+(?::\d{1,5})?)\b"
)
_MIN_EXPLICIT_SECRET_LEN = 4
_REPORT_FINGERPRINT_MARKERS = ('"schema_version"', '"task_suite_version"', '"selected_tasks"')


def format_exception_failure_reason(exc: BaseException, *, label: str = "runtime_error") -> str:
    """Return a fixed exception-class reason without ever copying ``str(exc)``."""

    return f"{label}: {type(exc).__name__}"


def sanitize_text(value: str, *, extra_secrets: Iterable[str] = ()) -> str:
    """Scrub credentials, explicit secrets, URIs, hosts, IPs, emails, phones, and home paths."""

    cleaned = _CONTROL_CHARS_RE.sub("", str(value))
    cleaned, _ = _SENSITIVE_RULES.redact(cleaned)
    cleaned = _SHORT_BEARER_RE.sub(r"\1[REDACTED]", cleaned)
    cleaned = _ASSIGNED_SECRET_RE.sub(r"\1\2[REDACTED]", cleaned)
    secrets = sorted(
        {s.strip() for s in extra_secrets if isinstance(s, str) and len(s.strip()) >= _MIN_EXPLICIT_SECRET_LEN},
        key=len,
        reverse=True,
    )
    for secret in secrets:
        cleaned = cleaned.replace(secret, "[REDACTED]")
    for pattern, repl in (
        (_ANY_URI_RE, "[REDACTED_URL]"),
        (_EMAIL_RE, "[REDACTED_EMAIL]"),
        (_PHONE_RE, "[REDACTED_PHONE]"),
        (_HOME_PATH_RE, "[REDACTED_PATH]"),
        (_IPV4_RE, "[REDACTED_HOST]"),
        (_IPV6_RE, "[REDACTED_HOST]"),
        (_HOST_PORT_RE, "[REDACTED_HOST]"),
        (_NAMED_HOST_RE, r"\1 [REDACTED_HOST]"),
    ):
        cleaned = pattern.sub(repl, cleaned)
    return cleaned


class SettingsSnapshot(BaseModel):
    """Allowlisted, non-secret settings recorded in an evaluation report (``extra='forbid'``)."""

    model_config = ConfigDict(extra="forbid")

    model_provider: str = Field(..., min_length=1)
    model_id: str = Field(..., min_length=1)
    litellm_api_mode: str = ""
    reasoning_effort: str = ""
    disable_reasoning: bool = False
    supports_image_input: bool = True
    max_output_tokens: int | None = Field(default=None, ge=1)
    context_window_tokens: int | None = Field(default=None, ge=1)
    default_agent_type: str = Field(default="CodeWritingAgent", min_length=1)
    tool_presentation: str = Field(default=DEFAULT_TOOL_PRESENTATION, min_length=1)
    authorization_enabled: bool = False
    max_tool_calls: int | None = Field(default=None, ge=1)
    max_model_calls: int | None = Field(default=None, ge=1)


class TaskAttemptResult(BaseModel):
    """Metrics and deterministic code-scored outcome for one task attempt.

    Normalized token semantics (Anthropic and OpenAI/LiteLLM):
    - ``input_tokens``: all input tokens sent to the model, cached reads and cache writes included.
    - ``cached_tokens``: subset of ``input_tokens`` read from prompt cache (always ``<= input_tokens``).
    - ``output_tokens``: all output tokens generated by the model.
    """

    model_config = ConfigDict(extra="forbid")

    task_id: str = Field(..., min_length=1)
    task_version: str = Field(..., min_length=1)
    agent_type: str = Field(..., min_length=1)
    repeat_index: int = Field(..., ge=1)
    outcome: str = Field(..., min_length=1)
    passed: bool
    failure_reasons: list[str] = Field(default_factory=list)
    input_tokens: int = Field(default=0, ge=0)
    cached_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    model_calls: int = Field(default=0, ge=0)
    failed_model_calls: int = Field(default=0, ge=0)
    failed_model_call_tokens: int = Field(default=0, ge=0)
    tool_calls: int = Field(default=0, ge=0)
    repeated_identical_calls: int = Field(default=0, ge=0)
    seconds: float = Field(default=0.0, ge=0.0)

    @model_validator(mode="after")
    def _validate_outcome(self) -> TaskAttemptResult:
        if self.outcome not in VALID_OUTCOMES:
            raise ValueError(f"Unsupported outcome {self.outcome!r}; expected one of {sorted(VALID_OUTCOMES)}.")
        if self.passed != (self.outcome == OUTCOME_PASSED):
            raise ValueError(f"passed={self.passed} does not match outcome={self.outcome!r}.")
        if self.cached_tokens > self.input_tokens:
            raise ValueError(f"cached_tokens ({self.cached_tokens}) cannot exceed input_tokens ({self.input_tokens}).")
        self.seconds = round(float(self.seconds), 4)
        return self


class EvalRunReport(BaseModel):
    """Versioned JSON report for a replay or live evaluation run."""
    model_config = ConfigDict(extra="forbid")
    schema_version: int = Field(default=SCHEMA_VERSION)
    mode: str = Field(..., min_length=1)
    created_at_utc: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")
    )
    git_commit: str = Field(default="unknown", min_length=1)
    git_dirty: bool | None = None
    task_suite_version: str = Field(default=TASK_SUITE_VERSION, min_length=1)
    repeats: int = Field(..., ge=1)
    selected_tasks: list[str] = Field(default_factory=list)
    stopped_by_call_limit: bool = False
    signal_gap_accepted: bool = False
    settings: SettingsSnapshot
    attempts: list[TaskAttemptResult] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_report(self) -> EvalRunReport:
        if self.schema_version != SCHEMA_VERSION:
            raise ValueError(f"Unsupported report schema_version={self.schema_version}; expected {SCHEMA_VERSION}.")
        if self.mode not in VALID_MODES:
            raise ValueError(f"Unsupported mode {self.mode!r}; expected one of {sorted(VALID_MODES)}.")
        return self


def sanitize_report(report: EvalRunReport, *, extra_secrets: Iterable[str] = ()) -> EvalRunReport:
    """Return a sanitized copy scrubbing only free-text fields, never structural enums/identifiers."""
    secrets = tuple(extra_secrets)
    cleaned_model_id = sanitize_text(report.settings.model_id, extra_secrets=secrets).strip() or "[REDACTED_MODEL]"
    cleaned_attempts = [
        a.model_copy(update={"failure_reasons": [sanitize_text(r, extra_secrets=secrets) for r in a.failure_reasons]})
        for a in report.attempts
    ]
    return report.model_copy(
        update={"settings": report.settings.model_copy(update={"model_id": cleaned_model_id}), "attempts": cleaned_attempts}
    )


def _is_eval_report_file(path: Path) -> bool:
    if path.suffix.lower() != ".json" or not path.is_file() or path.is_symlink():
        return False
    try:
        with path.open("r", encoding="utf-8", errors="ignore") as handle:
            head = handle.read(1024)
    except OSError:
        return False
    return all(marker in head for marker in _REPORT_FINGERPRINT_MARKERS)


def detect_git_state(repo_root: Path | None = None, *, ignore_paths: Iterable[Path] = ()) -> tuple[str, bool | None]:
    """Return ``(short_commit, is_dirty)`` for ``repo_root``, ignoring untracked eval report files."""
    root = (repo_root or Path(__file__).resolve().parents[2]).resolve()
    ignored = {Path(p).expanduser().resolve() for p in ignore_paths}
    try:
        head = subprocess.run(["git", "rev-parse", "--short=12", "HEAD"], cwd=str(root), capture_output=True, text=True, timeout=5, check=False)
        if head.returncode != 0:
            return "unknown", None
        commit = head.stdout.strip() or "unknown"
        status = subprocess.run(["git", "status", "--porcelain", "-z", "-uall"], cwd=str(root), capture_output=True, text=True, timeout=5, check=False)
    except (OSError, subprocess.SubprocessError):
        return "unknown", None
    if status.returncode != 0:
        return commit, None
    entries, idx = [e for e in status.stdout.split("\0") if e], 0
    while idx < len(entries):
        code, rel_path = entries[idx][:2], entries[idx][3:]
        idx += 2 if code[0] in ("R", "C") else 1
        if code == "??":
            candidate = (root / rel_path).resolve()
            if candidate in ignored or _is_eval_report_file(candidate):
                continue
        return commit, True
    return commit, False


def save_report(report: EvalRunReport, path: Path, *, extra_secrets: Iterable[str] = ()) -> Path:
    """Sanitize and atomically write ``report`` as formatted JSON to ``path``."""

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(sanitize_report(report, extra_secrets=extra_secrets).model_dump(mode="json"), indent=2) + "\n"
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, target)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    return target


def load_report(path: Path) -> EvalRunReport:
    """Read and validate a versioned evaluation report JSON file."""

    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("Evaluation report JSON root must be an object.")
    version = raw.get("schema_version")
    if version != SCHEMA_VERSION:
        raise ValueError(f"Unsupported report schema_version={version!r}; expected {SCHEMA_VERSION}.")
    return EvalRunReport.model_validate(raw)
