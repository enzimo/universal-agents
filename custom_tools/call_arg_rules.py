"""Shared argument normalization and input-validation helpers for multi-decision tools.

Both the tool implementations and ``custom_agents.call_access_checks`` call
these pure leaf helpers so the pre-tool access hook and the tools agree on
case/whitespace normalization, boolean coercion, and input-only rejection
guards (preventing missed secondary checks or unnecessary grant consumption on
invalid inputs).

This module intentionally has zero imports from ``custom_agents`` or other
``custom_tools`` modules so the production runtime import graph remains acyclic.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Optional

from custom_messages.enums import AfterActionReportReviewStatus
from python_env_lifecycle import request_environment_name

PYTHON_ENV_ACTIONS = frozenset({"create", "write_file", "inspect", "install", "run", "list", "delete"})
PYTHON_ENV_UNCONFINED_ACTIONS = frozenset({"install", "run"})
_PYTHON_ENV_SAFE_NAME_RE = re.compile(r"[^a-zA-Z0-9._-]+")
_REPORT_SITE_KIND = "report"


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


def is_report_site_kind(site_kind: Any) -> bool:
    """Whether ``site_kind`` normalizes to the coder-critic ``report`` kind."""

    text = str(site_kind).strip() if site_kind is not None else ""
    normalized = text.lower().replace("-", "_").replace(" ", "_") or "article"
    return normalized == _REPORT_SITE_KIND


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


__all__ = [
    "KnowledgeLesson",
    "PYTHON_ENV_ACTIONS",
    "PYTHON_ENV_UNCONFINED_ACTIONS",
    "is_report_site_kind",
    "lesson_problem",
    "normalize_python_env_action",
    "parse_after_action_report_review_status",
    "parse_bool_arg",
    "resolve_python_env_slug",
    "safe_python_env_slug",
]
