"""Versioned JSON schema, allowlisted settings snapshot, and redaction for agent evals."""

from __future__ import annotations

import json
import os
import re
import subprocess
import tempfile
from collections.abc import Iterable
from datetime import datetime, timezone
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, model_validator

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
VALID_OUTCOMES = frozenset(
    {OUTCOME_PASSED, OUTCOME_FAILED, OUTCOME_ERROR, OUTCOME_BUDGET_EXCEEDED}
)

_SENSITIVE_RULES = SensitiveContentRules()
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_SHORT_BEARER_RE = re.compile(r"(?i)\b(bearer\s+)([^\s\"'<>]{8,})")
_ASSIGNED_SECRET_RE = re.compile(
    r"(?i)\b(api[_-]?key|access[_-]?key|secret[_-]?key|auth[_-]?token|access[_-]?token|"
    r"refresh[_-]?token|client[_-]?secret|password|passwd|pwd|secret|token)\b"
    r"([\"']?\s*[:=]\s*[\"']?)(?!\[REDACTED\])([^\s\"'`,;]{6,})"
)
_ANY_URI_RE = re.compile(r"\b[a-z][a-z0-9+.-]{1,20}://[^\s\"'<>]+", re.IGNORECASE)
_EMAIL_RE = re.compile(
    r"(?<![\w.%+:/-])[A-Za-z0-9._%+-]+@(?:[A-Za-z0-9-]+\.)+[A-Za-z]{2,}\b"
)
_PHONE_RE = re.compile(
    r"(?<![\w.+/-])(?:\+[1-9][\d ().-]{8,18}\d|\(\d{3}\)\s*\d{3}[ .-]\d{4}|\b\d{3}-\d{3}-\d{4}\b)"
)
_HOME_PATH_RE = re.compile(
    r"(?:/home/|/Users/|[A-Za-z]:\\+Users\\+)[A-Za-z0-9._-]+(?:[/\\][^\s\"'<>]*)?"
)
_IPV4_RE = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}(?::\d{1,5})?\b")
_HOST_PORT_RE = re.compile(
    r"\b(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+[a-z]{2,}:\d{1,5}\b",
    re.IGNORECASE,
)
_NAMED_HOST_RE = re.compile(
    r"(?i)\b(host|server|endpoint|proxy)\s+"
    r"([a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?(?:\.[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?)+(?::\d{1,5})?)\b"
)
_MIN_EXPLICIT_SECRET_LEN = 4


def format_exception_failure_reason(
    exc: BaseException,
    *,
    label: str = "runtime_error",
) -> str:
    """Return a fixed exception-class reason without ever copying ``str(exc)``."""

    return f"{label}: {type(exc).__name__}"


def sanitize_text(value: str, *, extra_secrets: Iterable[str] = ()) -> str:
    """Scrub credentials, explicit secrets, URIs, hosts, IPs, emails, phones, and home paths."""

    cleaned = _CONTROL_CHARS_RE.sub("", str(value))
    cleaned, _ = _SENSITIVE_RULES.redact(cleaned)
    cleaned = _SHORT_BEARER_RE.sub(r"\1[REDACTED]", cleaned)
    cleaned = _ASSIGNED_SECRET_RE.sub(r"\1\2[REDACTED]", cleaned)

    secrets = sorted(
        {
            secret.strip()
            for secret in extra_secrets
            if isinstance(secret, str) and len(secret.strip()) >= _MIN_EXPLICIT_SECRET_LEN
        },
        key=len,
        reverse=True,
    )
    for secret in secrets:
        cleaned = cleaned.replace(secret, "[REDACTED]")

    cleaned = _ANY_URI_RE.sub("[REDACTED_URL]", cleaned)
    cleaned = _EMAIL_RE.sub("[REDACTED_EMAIL]", cleaned)
    cleaned = _PHONE_RE.sub("[REDACTED_PHONE]", cleaned)
    cleaned = _HOME_PATH_RE.sub("[REDACTED_PATH]", cleaned)
    cleaned = _IPV4_RE.sub("[REDACTED_HOST]", cleaned)
    cleaned = _HOST_PORT_RE.sub("[REDACTED_HOST]", cleaned)
    cleaned = _NAMED_HOST_RE.sub(r"\1 [REDACTED_HOST]", cleaned)
    return cleaned


class SettingsSnapshot(BaseModel):
    """Allowlisted, non-secret settings recorded in an evaluation report.

    Endpoint URLs, API keys, file paths, and host details are omitted;
    ``extra="forbid"`` rejects accidental inclusion.
    """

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
    tool_presentation: str = Field(default="full_definitions", min_length=1)
    authorization_enabled: bool = False
    max_tool_calls: int | None = Field(default=None, ge=1)
    max_model_calls: int | None = Field(default=None, ge=1)


class TaskAttemptResult(BaseModel):
    """Metrics and deterministic code-scored outcome for one task attempt.

    Token semantics (normalized across Anthropic and OpenAI/LiteLLM adapters):
    - ``input_tokens``: all input tokens sent to the model, including cached
      reads and cache writes, so ``input_tokens + output_tokens`` is invariant
      to cache warmth.
    - ``cached_tokens``: subset of ``input_tokens`` read from prompt cache
      (``cacheReadInputTokens``); always ``<= input_tokens``.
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
    input_tokens: int = Field(
        default=0,
        ge=0,
        description="All input tokens sent to the model, cached reads and cache writes included.",
    )
    cached_tokens: int = Field(
        default=0,
        ge=0,
        description="Subset of input_tokens served from prompt cache (cacheReadInputTokens).",
    )
    output_tokens: int = Field(
        default=0,
        ge=0,
        description="All output tokens generated by the model.",
    )
    model_calls: int = Field(default=0, ge=0)
    tool_calls: int = Field(default=0, ge=0)
    repeated_identical_calls: int = Field(default=0, ge=0)
    seconds: float = Field(default=0.0, ge=0.0)

    @model_validator(mode="after")
    def _validate_outcome(self) -> TaskAttemptResult:
        if self.outcome not in VALID_OUTCOMES:
            raise ValueError(
                f"Unsupported outcome {self.outcome!r}; expected one of {sorted(VALID_OUTCOMES)}."
            )
        if self.passed != (self.outcome == OUTCOME_PASSED):
            raise ValueError(f"passed={self.passed} does not match outcome={self.outcome!r}.")
        if self.cached_tokens > self.input_tokens:
            raise ValueError(
                f"cached_tokens ({self.cached_tokens}) cannot exceed input_tokens ({self.input_tokens})."
            )
        self.seconds = round(float(self.seconds), 4)
        return self


class EvalRunReport(BaseModel):
    """Versioned JSON report for a replay or live evaluation run."""

    model_config = ConfigDict(extra="forbid")

    schema_version: int = Field(default=SCHEMA_VERSION)
    mode: str = Field(..., min_length=1)
    created_at_utc: str = Field(
        default_factory=lambda: datetime.now(timezone.utc)
        .replace(microsecond=0)
        .isoformat()
        .replace("+00:00", "Z")
    )
    git_commit: str = Field(default="unknown", min_length=1)
    git_dirty: bool | None = None
    task_suite_version: str = Field(default=TASK_SUITE_VERSION, min_length=1)
    repeats: int = Field(..., ge=1)
    selected_tasks: list[str] = Field(default_factory=list)
    stopped_by_call_limit: bool = False
    settings: SettingsSnapshot
    attempts: list[TaskAttemptResult] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_report(self) -> EvalRunReport:
        if self.schema_version != SCHEMA_VERSION:
            raise ValueError(
                f"Unsupported report schema_version={self.schema_version}; expected {SCHEMA_VERSION}."
            )
        if self.mode not in VALID_MODES:
            raise ValueError(
                f"Unsupported mode {self.mode!r}; expected one of {sorted(VALID_MODES)}."
            )
        return self


def _sanitize_value(value: object, secrets: tuple[str, ...]) -> object:
    if isinstance(value, str):
        return sanitize_text(value, extra_secrets=secrets)
    if isinstance(value, list):
        return [_sanitize_value(item, secrets) for item in value]
    if isinstance(value, dict):
        return {key: _sanitize_value(val, secrets) for key, val in value.items()}
    return value


def sanitize_report(
    report: EvalRunReport,
    *,
    extra_secrets: Iterable[str] = (),
) -> EvalRunReport:
    """Return a sanitized copy of ``report`` with every string field scrubbed."""

    cleaned = _sanitize_value(report.model_dump(mode="json"), tuple(extra_secrets))
    return EvalRunReport.model_validate(cleaned)


def detect_git_state(repo_root: Path | None = None) -> tuple[str, bool | None]:
    """Return ``(short_commit, is_dirty)`` for ``repo_root``, or ``('unknown', None)``."""

    cwd = str(repo_root or Path(__file__).resolve().parents[2])
    try:
        head = subprocess.run(
            ["git", "rev-parse", "--short=12", "HEAD"],
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if head.returncode != 0:
            return "unknown", None
        commit = head.stdout.strip() or "unknown"
        status = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return "unknown", None
    return commit, (bool(status.stdout.strip()) if status.returncode == 0 else None)


def save_report(
    report: EvalRunReport,
    path: Path,
    *,
    extra_secrets: Iterable[str] = (),
) -> Path:
    """Sanitize and atomically write ``report`` as formatted JSON to ``path``."""

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    clean = sanitize_report(report, extra_secrets=extra_secrets)
    payload = json.dumps(clean.model_dump(mode="json"), indent=2) + "\n"

    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{target.name}.",
        suffix=".tmp",
        dir=str(target.parent),
    )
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
        raise ValueError(
            f"Unsupported report schema_version={version!r}; expected {SCHEMA_VERSION}."
        )
    return EvalRunReport.model_validate(raw)
