"""Knowledge page revision milestones (20, 50, 100): silent administrator Inbox notices.

Owner decision 2026-12-01 (#6): every revision in ``knowledge_revisions`` is
kept forever (zero pruning). When any knowledge page reaches 20, 50, or 100
revisions, administrators receive one silent Inbox notice per
``(page_id, milestone)`` using a deterministic ``notice_id`` backed by a
durable ``knowledge_revision_milestone_notices`` marker table so restarts,
concurrent writes, and 180-day ``access_notices`` pruning never duplicate a
notice.

- **Write path** (``notify_revision_milestone_if_needed``): called by
  ``KnowledgeService`` right after a committed page write or merge when
  ``page.revision in KNOWLEDGE_REVISION_MILESTONES``. Failures are logged so a
  notice error never fails a committed write; periodic reconciliation catches
  any missed notice.
- **Periodic reconciliation** (``reconcile_revision_milestones``): called from
  the manager's daily storage-usage pass. For any page at or above the lowest
  milestone (20) whose highest crossed milestone exceeds the recorded marker,
  it emits ONE notice for that highest crossed milestone only — so a
  pre-existing 120-revision page triggers one notice (for milestone 100) rather
  than spamming three separate notices at once.
- **Privacy**: personal pages (``KnowledgeSpace.PERSONAL``) are counted for
  storage visibility, but administrator notices and Status page summaries never
  disclose their private slug or title (they name only the opaque ``page_id``).
"""

from __future__ import annotations

import hashlib
import logging
from datetime import datetime, timezone
from typing import Callable, Protocol

from ua_kernel.person_roles import PERSON_ROLE_ADMIN
from custom_messages.contracts.access_v2 import AccessNoticeKind, AccessNoticeV1
from custom_messages.records.knowledge import HighRevisionPage, KnowledgePage
from ua_kernel.knowledge.vocabulary import (
    KNOWLEDGE_REVISION_MILESTONES,
    LOWEST_REVISION_MILESTONE,
    KnowledgeSpace,
    PageStatus,
)

logger = logging.getLogger(__name__)

REVISION_MILESTONE_NOTICE_PREFIX = "kb_rev_milestone"
_MAX_RAW_PAGE_ID_LEN = 80
_RECONCILE_PAGE_LIMIT = 10_000


class MilestoneStore(Protocol):
    """Repository subset needed for milestone bookkeeping (avoids importing ``storage`` here)."""

    def high_revision_pages(
        self, *, team_id: str, min_revision: int = LOWEST_REVISION_MILESTONE, limit: int = 50
    ) -> list[HighRevisionPage]: ...

    def announced_revision_milestones(self, *, team_id: str) -> dict[str, int]: ...

    def max_announced_revision_milestone(self, *, team_id: str, page_id: str) -> int: ...

    def record_revision_milestone(
        self, *, team_id: str, page_id: str, milestone: int, now: datetime
    ) -> None: ...


NoticeSender = Callable[[AccessNoticeV1], bool]


def highest_crossed_milestone(revision: int) -> int | None:
    """The highest milestone in ``KNOWLEDGE_REVISION_MILESTONES`` at or below ``revision``, or None."""

    crossed = [m for m in KNOWLEDGE_REVISION_MILESTONES if revision >= m]
    return max(crossed) if crossed else None


def revision_milestone_notice_id(page_id: str, milestone: int) -> str:
    """Deterministic notice id per ``(page_id, milestone)``, guaranteed <= 120 chars."""

    token = page_id if len(page_id) <= _MAX_RAW_PAGE_ID_LEN else hashlib.sha256(page_id.encode("utf-8")).hexdigest()[:32]
    return f"{REVISION_MILESTONE_NOTICE_PREFIX}:{token}:{int(milestone)}"


def public_page_label(
    *, space: KnowledgeSpace, page_id: str, slug: str, title: str = "", status: PageStatus = PageStatus.ACTIVE
) -> str:
    """Administrator-visible label for a page; never discloses personal page slugs or titles."""

    if space is KnowledgeSpace.PERSONAL:
        base = f"personal page ({page_id})"
    else:
        reference = f"{KnowledgeSpace.TEAM.value}/{slug}"
        base = f"{title} ({reference})" if title else reference
    return f"{base} [archived]" if status is PageStatus.ARCHIVED else base


def revision_milestone_notice(
    *,
    team_id: str,
    page_id: str,
    space: KnowledgeSpace,
    slug: str,
    title: str,
    revision: int,
    milestone: int,
    status: PageStatus = PageStatus.ACTIVE,
    now: datetime,
) -> AccessNoticeV1:
    """Build one silent administrator Inbox notice for a crossed revision milestone."""

    label = public_page_label(space=space, page_id=page_id, slug=slug, title=title, status=status)
    if space is KnowledgeSpace.PERSONAL:
        headline = f"A personal knowledge page reached {milestone} revisions"
        detail = f"Personal knowledge page ({page_id}) now has {revision} revisions (crossed the {milestone}-revision milestone)."
    else:
        reference = f"{KnowledgeSpace.TEAM.value}/{slug}"
        headline = f"Knowledge page {reference} reached {milestone} revisions"
        detail = f"{label} now has {revision} revisions (crossed the {milestone}-revision milestone)."
    if space is KnowledgeSpace.PERSONAL or status is PageStatus.ARCHIVED:
        visibility = "High-revision pages also appear on the Status page (/webchat?view=status)."
    else:
        visibility = (
            "High-revision pages also appear on the Status page (/webchat?view=status) and in "
            "the Knowledge Curator's report."
        )
    summary = (
        f"{detail}\n\n"
        "Every knowledge page revision is kept forever, so frequently edited pages grow the database over time. "
        "Review whether this page is being edited repeatedly by agents, or whether it should be stabilized or split "
        f"into smaller linked pages. {visibility}"
    )
    return AccessNoticeV1(
        notice_id=revision_milestone_notice_id(page_id, milestone),
        team_id=team_id,
        kind=AccessNoticeKind.KNOWLEDGE_NEEDS_ATTENTION,
        recipient_person_id=None,
        recipient_roles=(PERSON_ROLE_ADMIN,),
        title=headline[:400],
        summary=summary[:4000],
        created_at_utc=now,
    )


def notify_revision_milestone_if_needed(
    repository: MilestoneStore,
    page: KnowledgePage,
    *,
    send_notice_once: NoticeSender | None,
    now: datetime | None = None,
    event_logger: logging.Logger | None = None,
) -> bool:
    """Emit a silent admin Inbox notice when a committed write lands on a milestone revision.

    Errors are logged rather than raised so notice delivery never breaks a
    committed knowledge write; periodic reconciliation will retry on the next pass.
    """

    if send_notice_once is None or page.revision not in KNOWLEDGE_REVISION_MILESTONES:
        return False
    milestone = page.revision
    log = event_logger or logger
    stamp = now or datetime.now(timezone.utc)
    try:
        if repository.max_announced_revision_milestone(team_id=page.team_id, page_id=page.page_id) >= milestone:
            return False
        notice = revision_milestone_notice(
            team_id=page.team_id,
            page_id=page.page_id,
            space=page.space,
            slug=page.slug,
            title=page.title,
            revision=page.revision,
            milestone=milestone,
            status=page.status,
            now=stamp,
        )
        # Store the notice before the marker: a crash between the two finds the same deterministic notice_id.
        stored = bool(send_notice_once(notice))
        repository.record_revision_milestone(
            team_id=page.team_id, page_id=page.page_id, milestone=milestone, now=stamp
        )
    except Exception:  # noqa: BLE001 - committed page write must not fail; reconciliation retries
        log.exception(
            "Could not announce a knowledge page revision milestone; reconciliation will retry. "
            "event=knowledge_revision_milestone_notice_failed team_id=%s page_id=%s milestone=%s",
            page.team_id,
            page.page_id,
            milestone,
        )
        return False
    if stored:
        log.info(
            "Announced a knowledge page revision milestone to administrators. "
            "event=knowledge_revision_milestone_announced team_id=%s page_id=%s space=%s revision=%s milestone=%s notice_id=%s",
            page.team_id,
            page.page_id,
            page.space.value,
            page.revision,
            milestone,
            notice.notice_id,
        )
    return stored


def reconcile_revision_milestones(
    repository: MilestoneStore,
    *,
    team_id: str,
    send_notice_once: NoticeSender,
    now: datetime | None = None,
    event_logger: logging.Logger | None = None,
) -> int:
    """Reconcile all pages at or above the lowest milestone, emitting at most one notice per page.

    Pre-existing pages already past multiple milestones (for example 120
    revisions) emit ONE notice for their highest crossed milestone (100) so
    upgrading an existing instance never spams three separate notices at once.
    ``send_notice_once`` must raise on storage error (do not wrap errors into
    False) so a failed notice store never records the milestone marker.
    """

    log = event_logger or logger
    stamp = now or datetime.now(timezone.utc)
    pages = repository.high_revision_pages(
        team_id=team_id, min_revision=LOWEST_REVISION_MILESTONE, limit=_RECONCILE_PAGE_LIMIT
    )
    if not pages:
        return 0
    announced = repository.announced_revision_milestones(team_id=team_id)
    emitted = 0
    for page in pages:
        highest = highest_crossed_milestone(page.revision)
        if highest is None or announced.get(page.page_id, 0) >= highest:
            continue
        notice = revision_milestone_notice(
            team_id=page.team_id,
            page_id=page.page_id,
            space=page.space,
            slug=page.slug,
            title=page.title,
            revision=page.revision,
            milestone=highest,
            status=page.status,
            now=stamp,
        )
        try:
            stored = bool(send_notice_once(notice))
            repository.record_revision_milestone(
                team_id=page.team_id, page_id=page.page_id, milestone=highest, now=stamp
            )
        except Exception:  # noqa: BLE001 - isolate one page failure so other pages still reconcile
            log.exception(
                "Could not reconcile a knowledge page revision milestone; it will retry on the next pass. "
                "event=knowledge_revision_milestone_reconcile_failed team_id=%s page_id=%s milestone=%s",
                page.team_id,
                page.page_id,
                highest,
            )
            continue
        announced[page.page_id] = highest
        if stored:
            emitted += 1
            log.info(
                "Reconciled a knowledge page revision milestone notice for administrators. "
                "event=knowledge_revision_milestone_announced team_id=%s page_id=%s space=%s revision=%s milestone=%s notice_id=%s",
                page.team_id,
                page.page_id,
                page.space.value,
                page.revision,
                highest,
                notice.notice_id,
            )
    return emitted


__all__ = [
    "KNOWLEDGE_REVISION_MILESTONES",
    "LOWEST_REVISION_MILESTONE",
    "REVISION_MILESTONE_NOTICE_PREFIX",
    "MilestoneStore",
    "NoticeSender",
    "highest_crossed_milestone",
    "notify_revision_milestone_if_needed",
    "public_page_label",
    "reconcile_revision_milestones",
    "revision_milestone_notice",
    "revision_milestone_notice_id",
]
