"""After-action report review, knowledge lesson, and single-page site kind rules."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Optional

from custom_messages.enums import AfterActionReportReviewStatus

_REPORT_SITE_KIND = "report"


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
        review = runtime.run_sync(
            tasks.after_action_report_coordinator.get_after_action_report_review,
            review_id,
            person_id=person_id,
        )
    if review is None and report_id:
        review = runtime.run_sync(
            tasks.after_action_report_coordinator.get_after_action_report_review_by_report_id,
            report_id,
            person_id=person_id,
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


__all__ = [
    "KnowledgeLesson",
    "aar_review_matches_person",
    "is_report_site_kind",
    "lesson_problem",
    "lookup_pending_aar_review_for_lesson",
    "normalize_site_kind",
    "parse_after_action_report_review_status",
]
