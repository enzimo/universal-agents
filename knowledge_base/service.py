"""The knowledge service: trusted rules between callers and the store.

Callers (agent tools now; the curator and the gateway later) say who is acting
(``KnowledgeActor``, built from verified identity only) and what they want.
The service decides:

1. **Whose space.** ``personal/<slug>`` always means the actor's own person's
   space; there is no way to name another person's space. Work for no person
   (system work) has no personal space.
2. **Where a team change goes.** An agent working for a person never changes
   the team space directly: its change becomes a pending contribution, private
   to that person, until the curator (working for that person) or the person
   publishes it. The one exception is advance approval: when the agent and
   the person both hold ``fn:knowledge_publish`` for this work (decided by the
   ``may_publish`` port, ``custom_agents.knowledge_publish_access``), a write,
   note or archive without review flags is applied at once, with a fixed
   history entry (``PUBLISHED_WITH_ADVANCE_APPROVAL``). System work and people
   editing in the gateway change the team space directly.
3. **What is never stored** (``ua_kernel.knowledge.sensitive_content``): blocked
   content is refused everywhere; contact details, birth dates and text
   copied from the person's own memories are flagged for review on team-bound
   changes. System work cannot publish flagged content; a person must confirm
   it; a contribution carries the flags to its reviewer.
4. **Limits.** Agent writes carry the configured limits into the store, which
   checks them inside its write transaction. People's edits and publishing
   decisions carry none (sizes still apply).
5. **Merged names.** A merged page's name leads to the page it was merged
   into (``merge``): reading, noting, editing and linking by the old name reach
   the target, and nobody creates a new page under it, so old links never
   silently point at a different topic.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta, timezone
from typing import TYPE_CHECKING, Any, Callable, Iterable, Optional, Sequence

from access_control.ownership import (
    PRIVATE_READ,
    PRIVATE_UPDATE,
    RESOURCE_KNOWLEDGE_CONTRIBUTION,
    private_access,
)
from id_generation import new_id
from ua_kernel.memory_sensitivity import SET_BY_PERSON
from custom_messages.records.knowledge import (
    ConfirmedChange,
    ActivityReport,
    DeletedSavedAskPages,
    PageProblems,
    CODE_CONFLICT,
    CODE_DISABLED,
    CODE_EXISTS,
    CODE_INVALID,
    CODE_MERGED,
    CODE_NOT_ALLOWED,
    CODE_NOT_FOUND,
    CODE_NOT_PENDING,
    CODE_REVIEW_REQUIRED,
    CODE_SCOPE,
    CODE_SENSITIVE,
    KnowledgeActor,
    KnowledgeContribution,
    KnowledgeError,
    KnowledgeNote,
    KnowledgePage,
    KnowledgeRevision,
    KnowledgeWriteKey,
    KnowledgeWriteReceipt,
    PageChange,
    PageDraft,
    PageKey,
    PageMerge,
    SearchHit,
)
from knowledge_base.milestones import NoticeSender, notify_revision_milestone_if_needed
from ua_kernel.knowledge.sensitive_content import SensitiveContentRules
from knowledge_base.text import (
    link_targets,
    normalize_topic_filter,
    normalize_topic_path,
    overlaps,
    query_terms,
    slugify,
    text_fingerprint,
    written_links,
)
from storage.operation_outcomes import CommandOutcome
from storage.knowledge_repository import utc_text
from ua_kernel.knowledge.vocabulary import (
    CONTRIBUTION_ID_PREFIX,
    DEFAULT_PAGE_TYPE,
    DEFAULT_STALE_DAYS,
    OPEN_NOTES_READ_LIMIT,
    ChangeKind,
    ContributionKind,
    ContributionStatus,
    KnowledgeSpace,
    NoteStatus,
    PageStatus,
    PageType,
    WriteAction,
)
from knowledge_base.component_fences import validate_ua_component_fences
from runtime_settings.knowledge import KnowledgeSettings
from ua_kernel.knowledge.limits import KnowledgeWriteLimits
from ua_kernel.ports.knowledge import (
    SAVED_ASK_DELETE_REASON_HISTORY_CLEANUP,
    SAVED_ASK_PERMANENT_DELETE_REASONS,
)
from visual_language.ask_conversation import (
    ASK_CONVERSATION_PART_TAG,
    ASK_CONVERSATION_TAG,
    AskConversationMeta,
    AskConversationValidationError,
    SAVED_ASK_CONVERSATION_TAGS,
    extract_leading_front_matter_raw,
    is_saved_ask_conversation_body,
    is_saved_ask_conversation_page,
    resolve_ask_conversation_lenient,
    validate_ask_conversation_front_matter,
    validate_ask_conversation_slug,
)
from visual_language.components import ComponentValidationError
from visual_language.design import DesignValidationError, validate_page_design

if TYPE_CHECKING:
    from storage.knowledge_repository import KnowledgeRepository

PERSONAL_OVERLAP_KIND = "personal_memory_overlap"
# The team history entry of a published contribution, written by trusted code
# only (publish_contribution docstring).
PUBLISHED_AFTER_REVIEW: dict[ChangeKind, str] = {
    ChangeKind.CREATE: "New page published after review",
    ChangeKind.EDIT: "Edit published after review",
    ChangeKind.ARCHIVE: "Archived after review",
}
# The team history entry of a change applied under the person's advance
# approval (fn:knowledge_publish), written by trusted code for the same reason
# as PUBLISHED_AFTER_REVIEW: the agent's own summary of work for one person may
# carry that person's private context.
PUBLISHED_WITH_ADVANCE_APPROVAL: dict[ChangeKind, str] = {
    ChangeKind.CREATE: "New page published with advance approval",
    ChangeKind.EDIT: "Edit published with advance approval",
    ChangeKind.RESTORE: "Restored with advance approval",
    ChangeKind.ARCHIVE: "Archived with advance approval",
}
# The longest freeze a curator or person may set (a week).
MAX_FREEZE_MINUTES = 7 * 24 * 60
_PERSONAL_PAGES_COMPARED = 100
_NOTES_SHOWN = OPEN_NOTES_READ_LIMIT
_BACKLINKS_SHOWN = 20
_CONTRIBUTIONS_SHOWN = 20
# One page of the Web Chat Knowledge list (``browse``).
_BROWSE_PAGE_LIMIT = 50
# Links resolved for one shown page (``page_links``).
_LINKS_RESOLVED = 100

# Text of the person's own memories and personal pages, for the overlap check.
PersonalTexts = Callable[[str], Iterable[str]]
# Whether the acting agent may change team pages directly in this work for a
# person (advance approval, fn:knowledge_publish); asked only when it applies.
MayPublish = Callable[[KnowledgeActor], bool]


@dataclass(frozen=True)
class PageView:
    page: KnowledgePage
    revision: Optional[KnowledgeRevision]
    backlinks: list[KnowledgePage]
    open_notes: list[KnowledgeNote]
    pending_contributions: list[KnowledgeContribution]
    # The name the reader used when it was a merged page's name leading here.
    redirected_from: str = ""


@dataclass(frozen=True)
class PageLink:
    """One ``[[link]]`` in a page's text: as written, the page it opens, and whether that page exists."""

    written: str
    space: str
    slug: str
    exists: bool


@dataclass(frozen=True)
class MergeResult:
    """A merge as stored: the archived source and the target's new revision."""

    source: KnowledgePage
    target: KnowledgePage
    review_kinds: tuple[str, ...] = field(default=())


@dataclass(frozen=True)
class WriteResult:
    """What a write did: changed a page, added a note, or proposed a team change."""

    page: Optional[KnowledgePage] = None
    note: Optional[KnowledgeNote] = None
    contribution: Optional[KnowledgeContribution] = None
    review_kinds: tuple[str, ...] = field(default=())
    receipt: Optional[KnowledgeWriteReceipt] = None
    topic_preserved: bool = False

    @property
    def pending(self) -> bool:
        return (
            self.contribution is not None and self.contribution.status is ContributionStatus.PENDING
        ) or (self.receipt is not None and bool(self.receipt.contribution_id))


@dataclass(frozen=True)
class DraftInput:
    """A write request's fields.

    Empty title, body and page_type keep the current values on an edit.
    Omitted summary, tags and topic_path keep their values; an empty summary,
    tags or topic_path clears them.
    """

    title: str = ""
    body: str = ""
    summary: Optional[str] = None
    page_type: str = ""
    tags: Optional[list[str]] = None
    topic_path: Optional[str] = None


class KnowledgeService:
    def __init__(
        self,
        repository: KnowledgeRepository,
        *,
        settings: KnowledgeSettings,
        personal_texts: Optional[PersonalTexts] = None,
        send_notice_once: Optional[NoticeSender] = None,
        may_publish: Optional[MayPublish] = None,
        logger: Optional[logging.Logger] = None,
        clock: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
    ) -> None:
        self._repository = repository
        self._settings = settings
        self._limits = settings.limits
        self._rules = SensitiveContentRules.from_patterns(
            (pattern.name, pattern.pattern) for pattern in settings.sensitive_content.blocked_patterns
        )
        self._personal_texts = personal_texts
        self._send_notice_once = send_notice_once
        self._may_publish = may_publish
        self._logger = logger or logging.getLogger(__name__)
        self._clock = clock

    # -- references and spaces ---------------------------------------------------------

    def page_key(self, actor: KnowledgeActor, reference: str) -> PageKey:
        """``team/<slug>`` or ``personal/<slug>``; personal always means the actor's own person."""

        self._require_enabled()
        space_text, separator, name = (reference or "").strip().partition("/")
        space = _space(space_text) if separator else None
        slug = slugify(name)
        if space is None or not slug:
            raise KnowledgeError(
                CODE_INVALID,
                f"'{reference}' is not a page reference. Use team/<page-name> or personal/<page-name>, "
                "for example team/github-release-process.",
            )
        if space is KnowledgeSpace.PERSONAL:
            if not actor.work_person_id:
                raise KnowledgeError(
                    CODE_SCOPE,
                    "Personal pages exist only in work for a person; this work is for nobody. Use team/ pages.",
                )
            return PageKey(actor.team_id, space, actor.work_person_id, slug)
        return PageKey(actor.team_id, space, "", slug)

    def _readable_spaces(self, actor: KnowledgeActor, space: str) -> tuple[KnowledgeSpace, ...]:
        requested = (space or "all").strip().lower()
        if requested in ("", "all"):
            return (KnowledgeSpace.TEAM, KnowledgeSpace.PERSONAL) if actor.work_person_id else (KnowledgeSpace.TEAM,)
        chosen = _space(requested)
        if chosen is None:
            raise KnowledgeError(CODE_INVALID, "space must be all, team or personal.")
        if chosen is KnowledgeSpace.PERSONAL and not actor.work_person_id:
            raise KnowledgeError(CODE_SCOPE, "Personal pages exist only in work for a person; this work is for nobody.")
        return (chosen,)

    def _resolve_search_scope(
        self,
        actor: KnowledgeActor,
        space: str,
        topic_path: str,
    ) -> tuple[tuple[KnowledgeSpace, ...], str]:
        spaces = self._readable_spaces(actor, space)
        try:
            explicit_space, normalized_topic = normalize_topic_filter(topic_path)
        except ValueError as exc:
            raise KnowledgeError(CODE_INVALID, str(exc)) from exc
        if explicit_space is not None:
            if explicit_space is KnowledgeSpace.PERSONAL and not actor.work_person_id:
                raise KnowledgeError(
                    CODE_SCOPE,
                    "Personal pages exist only in work for a person; this work is for nobody.",
                )
            requested_space = (space or "all").strip().lower()
            if requested_space not in ("", "all") and explicit_space not in spaces:
                raise KnowledgeError(
                    CODE_INVALID,
                    f"topic_path '{normalized_topic}' does not belong to space '{requested_space}'.",
                )
            spaces = (explicit_space,)
        return spaces, normalized_topic

    # -- reads -------------------------------------------------------------------------

    def search(
        self,
        actor: KnowledgeActor,
        *,
        query: str,
        space: str = "all",
        page_type: str = "",
        tag: str = "",
        topic_path: str = "",
        limit: int = 0,
        offset: int = 0,
    ) -> list[SearchHit]:
        self._require_enabled()
        maximum = self._settings.search.max_results
        spaces, resolved_topic = self._resolve_search_scope(actor, space, topic_path)
        return self._repository.search(
            team_id=actor.team_id,
            reader_person_id=actor.work_person_id,
            spaces=spaces,
            terms=query_terms(query),
            page_type=_page_type(page_type) if page_type else "",
            tag=slugify(tag) if tag else "",
            topic_path=resolved_topic,
            limit=min(max(int(limit or maximum), 1), maximum),
            offset=max(int(offset or 0), 0),
        )

    def browse(
        self,
        actor: KnowledgeActor,
        *,
        query: str,
        space: str,
        limit: int,
        offset: int = 0,
        status: PageStatus = PageStatus.ACTIVE,
        page_type: str = "",
        tag: str = "",
        topic_path: str = "",
    ) -> tuple[list[SearchHit], int]:
        """One page of a person's page list, and how many pages match in all.

        For the Web Chat Knowledge page, which pages 20 at a time with a total
        (``ui/DESIGN.md``); ``search`` stays bounded by ``search.max_results``
        for agents. Spaces, and the type, tag and topic_path filters, follow the
        same rules as ``search``, and the total counts with the same filters.
        Active pages are shown by default; archived pages can be listed
        separately to restore them.
        """

        self._require_enabled()
        spaces, resolved_topic = self._resolve_search_scope(actor, space, topic_path)
        terms = query_terms(query)
        resolved_type = _page_type(page_type) if page_type else ""
        resolved_tag = slugify(tag) if tag else ""
        hits = self._repository.search(
            team_id=actor.team_id,
            reader_person_id=actor.work_person_id,
            spaces=spaces,
            terms=terms,
            page_type=resolved_type,
            tag=resolved_tag,
            topic_path=resolved_topic,
            limit=min(max(int(limit), 1), _BROWSE_PAGE_LIMIT),
            offset=max(int(offset), 0),
            status=status,
        )
        total = self._repository.count_pages(
            team_id=actor.team_id,
            reader_person_id=actor.work_person_id,
            spaces=spaces,
            terms=terms,
            status=status,
            page_type=resolved_type,
            tag=resolved_tag,
            topic_path=resolved_topic,
        )
        return hits, total

    def page_links(self, page: KnowledgePage, body: str, *, check_exists: bool = True) -> list[PageLink]:
        """Where each ``[[link]]`` in ``body`` (shown on ``page``) leads, for the Web Chat Knowledge page.

        The same rules as the stored links (``link_targets``): a bare name stays
        in the page's space and a team page never links into a personal space.
        A merged page's name counts as existing, because opening it reaches the
        page it was merged into. Only pages the reader of ``page`` may read are
        named: a personal link stays in ``page``'s own person's space.
        ``check_exists`` False reads nothing and marks every link missing (for
        sizing a reply inside a change's transaction, ``team_services.knowledge``).
        """

        links: list[PageLink] = []
        for written, target in written_links(body)[:_LINKS_RESOLVED]:
            resolved = link_targets(page.space, f"[[{target}]]")
            if not resolved:
                continue
            space, slug = resolved[0]
            key = PageKey(page.team_id, space, page.owner_person_id if space is KnowledgeSpace.PERSONAL else "", slug)
            exists = check_exists and (
                self._repository.get_redirect_target(key) is not None or self._repository.get_page(key) is not None
            )
            links.append(PageLink(written=written, space=space.value, slug=slug, exists=exists))
        return links

    def read(self, actor: KnowledgeActor, reference: str, *, revision: int = 0) -> PageView:
        page, redirected_from = self._resolved_page(actor, reference)
        snapshot = None
        if revision and revision != page.revision:
            snapshot = self._repository.get_revision(page.page_id, int(revision))
            if snapshot is None:
                raise KnowledgeError(CODE_NOT_FOUND, f"{page.reference()} has no revision {revision}.")
        pending: list[KnowledgeContribution] = []
        if page.space is KnowledgeSpace.TEAM and actor.work_person_id:
            pending = self._repository.list_contributions(
                team_id=actor.team_id,
                owner_person_id=actor.work_person_id,
                status=ContributionStatus.PENDING,
                page_id=page.page_id,
                limit=_CONTRIBUTIONS_SHOWN,
            )
        return PageView(
            page=page,
            revision=snapshot,
            backlinks=self._repository.backlinks(page, reader_person_id=actor.work_person_id, limit=_BACKLINKS_SHOWN),
            open_notes=self._repository.list_notes(page.page_id, status=NoteStatus.OPEN, limit=_NOTES_SHOWN),
            pending_contributions=pending,
            redirected_from=redirected_from,
        )

    def backlinks_to_name(self, actor: KnowledgeActor, reference: str) -> list[KnowledgePage]:
        """The backlinks ``read`` would show for a page not created yet: pages the actor may read that link to its name.

        For sizing a new page's reply before it is saved (``team_services.knowledge``).
        """

        key = self.page_key(actor, reference)
        stand_in = KnowledgePage(
            page_id="", team_id=key.team_id, space=key.space, owner_person_id=key.owner_person_id, slug=key.slug,
            title="", page_type="", summary="", tags=(), body="", status=PageStatus.ACTIVE, revision=0,
            frozen_until_utc=None, created_at_utc="", updated_at_utc="", updated_by_kind="", updated_by_agent_type="",
        )
        return self._repository.backlinks(stand_in, reader_person_id=actor.work_person_id, limit=_BACKLINKS_SHOWN)

    def history(self, actor: KnowledgeActor, reference: str, *, limit: int = 10) -> tuple[KnowledgePage, list[KnowledgeRevision]]:
        page = self._existing_page(actor, reference)
        return page, self._repository.list_revisions(page.page_id, limit=min(max(int(limit or 10), 1), 50))

    def _existing_page(self, actor: KnowledgeActor, reference: str) -> KnowledgePage:
        return self._resolved_page(actor, reference)[0]

    def _resolved_page(self, actor: KnowledgeActor, reference: str) -> tuple[KnowledgePage, str]:
        """The named page, following a merged page's name to its target; and that old name, if followed."""

        key = self.page_key(actor, reference)
        target = self._repository.get_redirect_target(key)
        if target is not None:
            return target, key.reference()
        page = self._repository.get_page(key)
        if page is None:
            raise KnowledgeError(
                CODE_NOT_FOUND,
                f"There is no page named {key.reference()}. Search with knowledge_search to find the right name.",
            )
        return page, ""

    # -- writes ------------------------------------------------------------------------

    def write(
        self,
        actor: KnowledgeActor,
        reference: str,
        draft: DraftInput,
        *,
        base_revision: int = 0,
        change_summary: str = "",
        confirm_review: bool = False,
        write_key: Optional[KnowledgeWriteKey] = None,
        command_outcome: Optional[CommandOutcome] = None,
    ) -> WriteResult:
        """Create (``base_revision`` 0) or edit a page, or propose the change when it needs review.

        ``command_outcome``: a person's command from the team services, whose outcome the
        store keeps with the change (``storage.operation_outcomes``).
        """

        self._require_enabled()
        receipt = self._write_receipt(actor, write_key)
        if receipt is not None:
            return WriteResult(receipt=receipt)
        try:
            return self._write_draft(
                actor, reference, draft, base_revision=base_revision, change_summary=change_summary,
                confirm_review=confirm_review, write_key=write_key, command_outcome=command_outcome,
            )
        except KnowledgeError:
            # Another identical call may commit after the initial receipt read
            # but before preflight sees its new page/revision. Recover its
            # outcome before asking the caller to change the original fields.
            receipt = self._write_receipt(actor, write_key)
            if receipt is not None:
                return WriteResult(receipt=receipt)
            raise

    def _write_draft(
        self,
        actor: KnowledgeActor,
        reference: str,
        draft: DraftInput,
        *,
        base_revision: int,
        change_summary: str,
        confirm_review: bool,
        write_key: Optional[KnowledgeWriteKey],
        command_outcome: Optional[CommandOutcome] = None,
    ) -> WriteResult:
        """Validate and save the draft; the write dispatcher handles committed retries."""

        metadata = (reference, draft.topic_path or "", *(str(tag) for tag in draft.tags or ()))
        # Check original names before normalization can remove a credential's
        # identifying punctuation, and before reference errors can echo it.
        self._require_not_blocked(
            actor, metadata, page_id="", action=WriteAction.CREATE if not base_revision else WriteAction.EDIT
        )
        key = self._write_key(self.page_key(actor, reference), base_revision)
        current = self._repository.get_page(key)
        if base_revision == 0 and current is not None:
            raise KnowledgeError(
                CODE_EXISTS,
                f"{key.reference()} already exists (revision {current.revision}). "
                "Read it, then pass base_revision to edit it.",
                {"page_id": current.page_id, "current_revision": current.revision},
            )
        if base_revision and current is None:
            raise KnowledgeError(CODE_NOT_FOUND, f"There is no page named {key.reference()} to edit.")
        page_draft = self._prepare_write_draft(key, current, draft, base_revision=base_revision)
        change_kind = ChangeKind.CREATE if current is None else (
            ChangeKind.RESTORE if current.status is PageStatus.ARCHIVED else ChangeKind.EDIT
        )
        # Unchanged status-only restores of archived saved Ask pages keep the
        # same validated ask_<16hex> thread_id masking as save_ask_conversation.
        saved_ask_meta = (
            resolve_ask_conversation_lenient(current.body)
            if current is not None and _is_saved_ask_page(current)
            else None
        )
        draft_texts = (
            _saved_ask_page_texts(key, page_draft, saved_ask_meta)
            if saved_ask_meta is not None
            else _page_texts(key, page_draft)
        )
        # The change summary goes into the page's history, so it is checked like the text.
        review = self._check_content(
            actor,
            key,
            (*draft_texts, *metadata, change_summary or ""),
            page_id=current.page_id if current else "",
            action=WriteAction.CREATE if current is None else WriteAction.EDIT,
        )
        direct_summary = self._direct_summary(
            actor, key, review, change_kind, change_summary, page_id=current.page_id if current else ""
        )
        if direct_summary is None:
            kind = ContributionKind.CREATE if current is None else ContributionKind.EDIT
            return self._propose(
                actor, key, kind, page_draft, current, base_revision, change_summary, review, write_key=write_key
            )
        change_summary = direct_summary
        self._require_review_confirmed(actor, review, confirm_review, page_id=current.page_id if current else "")
        page = self._repository.apply_page_change(
            self._change(key, base_revision, page_draft, PageStatus.ACTIVE, change_kind, change_summary, actor),
            limits=self._limits_for(actor),
            now=self._clock(),
            write_key=write_key,
            command_outcome=_confirming(command_outcome, review),
        )
        self._maybe_notify_revision_milestone(page)
        receipt = self._write_receipt(actor, write_key)
        return WriteResult(page=page, review_kinds=review, receipt=receipt)

    def _write_receipt(
        self, actor: KnowledgeActor, write_key: Optional[KnowledgeWriteKey]
    ) -> Optional[KnowledgeWriteReceipt]:
        """Only trusted review writes have a receipt; ordinary writes keep their existing path."""

        return self._repository.get_write_receipt(actor, write_key) if write_key is not None else None

    def _write_key(self, key: PageKey, base_revision: int) -> PageKey:
        """An edit by a merged page's name changes its target; a new page never takes that name."""

        target = self._repository.get_redirect_target(key)
        if target is None:
            return key
        if base_revision:
            return target.key
        raise KnowledgeError(
            CODE_MERGED,
            f"{key.reference()} was merged into {target.reference()}, and its name now leads there. "
            f"Edit {target.reference()} instead, or choose another name for a new page.",
            {"page_id": target.page_id, "redirects_to": target.reference()},
        )

    def _prepare_write_draft(
        self,
        key: PageKey,
        current: Optional[KnowledgePage],
        draft: DraftInput,
        *,
        base_revision: int,
    ) -> PageDraft:
        if current is not None and _is_saved_ask_page(current):
            if current.status is not PageStatus.ARCHIVED:
                raise KnowledgeError(
                    CODE_NOT_ALLOWED,
                    "Saved Ask conversation pages are read-only and cannot be edited. "
                    "You can still archive this page.",
                    {"page_id": current.page_id},
                )
            if current.revision != base_revision:
                raise KnowledgeError(
                    CODE_CONFLICT,
                    f"{key.reference()} changed since you read it: it is at revision {current.revision}, not "
                    f"{base_revision}. Read it again before restoring it.",
                    {"page_id": current.page_id, "current_revision": current.revision},
                )
            return _saved_ask_unchanged_restore_draft(current, draft)
        if current is not None and current.revision != base_revision:
            raise KnowledgeError(
                CODE_CONFLICT,
                f"{key.reference()} changed since you read it: it is at revision {current.revision}, not "
                f"{base_revision}. Read it again, merge your change, and save with the new revision.",
                {"page_id": current.page_id, "current_revision": current.revision},
            )
        page_draft = self._draft(draft, current, space=key.space)
        _require_no_saved_ask_metadata(
            page_draft,
            space=key.space.value,
            current=current,
            raw_body=draft.body or "",
        )
        return page_draft

    def save_ask_conversation(
        self,
        actor: KnowledgeActor,
        slug: str,
        draft: DraftInput,
        *,
        command_outcome: Optional[CommandOutcome] = None,
    ) -> WriteResult:
        """Trusted save path for a signed-in person's Ask conversation page.

        Always writes into ``actor.work_person_id``'s personal space, strictly
        validates the ``ask_conversation:`` front-matter block and reserved tag,
        replaces an existing saved page at the same slug when ``thread_id``
        matches (returning unchanged pages without bumping revision), and
        commits Part 1, any stale trailing-part archives, and the idempotency
        receipt inside a single repository write transaction that checks for a
        stored command outcome first (C02, C09, F27, C44).
        """
        self._require_enabled()
        key = self._saved_ask_key(actor, slug, draft)
        page_draft, meta = self._saved_ask_draft(draft)
        try:
            base_slug = validate_ask_conversation_slug(key.slug, meta)
        except AskConversationValidationError as exc:
            raise KnowledgeError(CODE_INVALID, str(exc)) from exc
        self._require_not_blocked(
            actor,
            _saved_ask_page_texts(key, page_draft, meta),
            page_id="",
            action=WriteAction.CREATE,
        )
        current = self._repository.get_page(key)
        if current is not None:
            current_meta = resolve_ask_conversation_lenient(current.body)
            if (
                not _is_saved_ask_page(current)
                or current_meta is None
                or current_meta.thread_id != meta.thread_id
            ):
                raise KnowledgeError(
                    CODE_EXISTS,
                    f"A different page already exists at {key.reference()}.",
                    {"page_id": current.page_id, "current_revision": current.revision},
                )
        archive_changes: tuple[PageChange, ...] = ()
        if meta.part is None or meta.part == 1:
            archive_changes = self._stale_ask_conversation_archive_changes(
                actor,
                base_slug=base_slug,
                thread_id=meta.thread_id,
                keep_part_count=meta.part_count if meta.part_count is not None else 1,
            )
        page, replaced, archived_trailing = self._upsert_saved_ask_page(
            actor,
            key,
            page_draft,
            meta,
            current=current,
            archive_changes=archive_changes,
            command_outcome=command_outcome,
        )
        self._logger.info(
            "Saved Ask conversation page. event=knowledge_ask_conversation_saved "
            "team_id=%s page_id=%s slug=%s revision=%s replaced=%s archived_trailing_parts=%s",
            actor.team_id,
            page.page_id,
            page.slug,
            page.revision,
            replaced,
            archived_trailing,
        )
        return WriteResult(page=page)

    def list_person_saved_ask_pages(
        self,
        *,
        team_id: str,
        owner_person_id: str,
    ) -> list[KnowledgePage]:
        """List all saved Ask conversation pages (active and archived) in one person's personal space.

        Narrow runtime helper for history clean-up planning and person removal.
        """
        cleaned_team = str(team_id or "").strip()
        cleaned_owner = str(owner_person_id or "").strip()
        if not cleaned_team or not cleaned_owner:
            raise KnowledgeError(
                CODE_NOT_ALLOWED,
                "Listing saved Ask conversation pages requires a team and owner person.",
            )
        return self._repository.list_personal_saved_ask_pages(
            team_id=cleaned_team,
            owner_person_id=cleaned_owner,
        )

    def permanently_delete_saved_ask_pages(
        self,
        *,
        team_id: str,
        owner_person_id: str,
        reason: str,
        page_ids: Optional[Sequence[str]] = None,
    ) -> DeletedSavedAskPages:
        """Permanently delete a person's saved Ask conversation pages (revisions, notes, links, events).

        Narrow deletion path reserved exclusively for ``history_cleanup`` (bounded strictly by
        ``page_ids`` from an approved clean-up plan) and ``person_removal`` (all saved Ask pages
        of the removed person). Never exposed to agent tools or ordinary page operations.
        """
        cleaned_reason = str(reason or "").strip()
        if cleaned_reason not in SAVED_ASK_PERMANENT_DELETE_REASONS:
            raise KnowledgeError(
                CODE_NOT_ALLOWED,
                "Permanent deletion of saved Ask conversation pages is only allowed for history clean-up or person removal.",
            )
        cleaned_team = str(team_id or "").strip()
        cleaned_owner = str(owner_person_id or "").strip()
        if not cleaned_team or not cleaned_owner:
            raise KnowledgeError(
                CODE_NOT_ALLOWED,
                "Permanent deletion of saved Ask conversation pages requires a team and owner person.",
            )
        if cleaned_reason == SAVED_ASK_DELETE_REASON_HISTORY_CLEANUP and page_ids is None:
            raise KnowledgeError(
                CODE_NOT_ALLOWED,
                "History clean-up deletion must name the exact saved Ask conversation page IDs in the plan.",
            )
        return self._repository.permanently_delete_saved_ask_pages(
            team_id=cleaned_team,
            owner_person_id=cleaned_owner,
            page_ids=page_ids,
            now=self._clock(),
            reason=cleaned_reason,
        )

    def _saved_ask_key(self, actor: KnowledgeActor, slug: str, draft: DraftInput) -> PageKey:
        if not actor.is_person or not actor.work_person_id:
            raise KnowledgeError(
                CODE_NOT_ALLOWED,
                "Only a signed-in person's Ask conversation save can write a saved conversation page.",
            )
        raw_slug = (slug or "").strip()
        normalized_slug = slugify(raw_slug)
        if not normalized_slug or normalized_slug != raw_slug:
            raise KnowledgeError(
                CODE_INVALID,
                "Saved Ask conversation page name must be a valid lowercase page slug.",
            )
        metadata = (normalized_slug, *(str(tag) for tag in draft.tags or ()))
        self._require_not_blocked(actor, metadata, page_id="", action=WriteAction.CREATE)
        key = PageKey(actor.team_id, KnowledgeSpace.PERSONAL, actor.work_person_id, normalized_slug)
        redirect = self._repository.get_redirect_target(key)
        if redirect is not None:
            raise KnowledgeError(
                CODE_MERGED,
                f"{key.reference()} was merged into {redirect.reference()}, and its name now leads there.",
                {"page_id": redirect.page_id, "redirects_to": redirect.reference()},
            )
        return key

    def _upsert_saved_ask_page(
        self,
        actor: KnowledgeActor,
        key: PageKey,
        page_draft: PageDraft,
        meta: AskConversationMeta,
        *,
        current: Optional[KnowledgePage] = None,
        archive_changes: Sequence[PageChange] = (),
        command_outcome: Optional[CommandOutcome],
    ) -> tuple[KnowledgePage, bool, int]:
        if current is None:
            current = self._repository.get_page(key)
        primary_change: Optional[PageChange] = None
        unchanged_page: Optional[KnowledgePage] = None
        replaced = False
        if current is None:
            primary_change = self._change(
                key, 0, page_draft, PageStatus.ACTIVE, ChangeKind.CREATE,
                "Saved Ask conversation", actor,
            )
        else:
            current_meta = resolve_ask_conversation_lenient(current.body)
            if (
                not _is_saved_ask_page(current)
                or current_meta is None
                or current_meta.thread_id != meta.thread_id
            ):
                raise KnowledgeError(
                    CODE_EXISTS,
                    f"A different page already exists at {key.reference()}.",
                    {"page_id": current.page_id, "current_revision": current.revision},
                )
            if _page_matches_active_draft(current, page_draft):
                unchanged_page = current
            else:
                change_kind = (
                    ChangeKind.RESTORE if current.status is PageStatus.ARCHIVED else ChangeKind.EDIT
                )
                primary_change = self._change(
                    key, current.revision, page_draft, PageStatus.ACTIVE, change_kind,
                    "Updated saved Ask conversation", actor,
                )
                replaced = True
        if primary_change is None and not archive_changes and command_outcome is None:
            assert unchanged_page is not None
            return unchanged_page, False, 0
        page, archived_pages = self._repository.apply_saved_ask_conversation_change(
            actor=actor,
            primary_change=primary_change,
            unchanged_page=unchanged_page,
            archive_changes=archive_changes,
            now=self._clock(),
            command_outcome=command_outcome,
        )
        if primary_change is not None:
            self._maybe_notify_revision_milestone(page)
        for archived in archived_pages:
            self._maybe_notify_revision_milestone(archived)
        return page, replaced, len(archived_pages)

    def _saved_ask_draft(self, draft: DraftInput) -> tuple[PageDraft, AskConversationMeta]:
        limits = self._limits
        title = " ".join((draft.title or "").split())
        body = _normalize_line_endings(draft.body or "").strip()
        summary = " ".join((draft.summary or "").split())
        if not title:
            raise KnowledgeError(CODE_INVALID, "A saved Ask conversation page needs a title.")
        if not body:
            raise KnowledgeError(CODE_INVALID, "A saved Ask conversation page needs text in its body.")
        _check_draft_field_lengths(title=title, summary=summary, body=body, limits=limits)
        try:
            meta = validate_ask_conversation_front_matter(body)
        except AskConversationValidationError as exc:
            raise KnowledgeError(CODE_INVALID, str(exc)) from exc
        _validate_draft_body_components(body)
        tags = tuple(dict.fromkeys(tag for tag in (slugify(str(t)) for t in (draft.tags or ())) if tag))
        if len(tags) > limits.max_tags:
            raise KnowledgeError(CODE_INVALID, f"A page may have at most {limits.max_tags} tags.")
        _validate_saved_ask_tags(tags, meta)
        page_type = _page_type(draft.page_type) if draft.page_type else DEFAULT_PAGE_TYPE.value
        return PageDraft(title=title, page_type=page_type, summary=summary, tags=tags, body=body, topic_path=""), meta

    def _stale_ask_conversation_archive_changes(
        self,
        actor: KnowledgeActor,
        *,
        base_slug: str,
        thread_id: str,
        keep_part_count: int,
    ) -> tuple[PageChange, ...]:
        """Build archive ``PageChange`` records for stale trailing parts without mutating storage."""
        prefix = f"{base_slug}-part-"
        candidates = self._repository.list_personal_pages_by_slug_prefix(
            team_id=actor.team_id,
            owner_person_id=actor.work_person_id,
            slug_prefix=prefix,
            status=PageStatus.ACTIVE,
        )
        changes: list[PageChange] = []
        for candidate in candidates:
            suffix = candidate.slug[len(prefix) :]
            if not suffix.isdigit():
                continue
            part_number = int(suffix)
            if part_number <= keep_part_count:
                continue
            candidate_meta = resolve_ask_conversation_lenient(candidate.body)
            if candidate_meta is None or candidate_meta.thread_id != thread_id:
                continue
            kept_draft = _draft_from_page(candidate)
            changes.append(
                self._change(
                    candidate.key,
                    candidate.revision,
                    kept_draft,
                    PageStatus.ARCHIVED,
                    ChangeKind.ARCHIVE,
                    "Superseded by updated saved Ask conversation",
                    actor,
                )
            )
        return tuple(changes)

    def add_note(
        self, actor: KnowledgeActor, reference: str, note: str, *, confirm_review: bool = False,
        command_outcome: Optional[CommandOutcome] = None,
    ) -> WriteResult:
        page = self._existing_page(actor, reference)
        _require_not_saved_ask_page(
            page,
            detail="Saved Ask conversation pages are read-only and cannot receive notes.",
        )
        text = (note or "").strip()
        if not text:
            raise KnowledgeError(CODE_INVALID, "The note is empty.")
        if len(text) > self._limits.max_note_chars:
            raise KnowledgeError(
                CODE_INVALID,
                f"The note has {len(text)} characters; the limit is {self._limits.max_note_chars}. Shorten it.",
            )
        review = self._check_content(actor, page.key, (text,), page_id=page.page_id, action=WriteAction.NOTE)
        if self._needs_contribution(actor, page.key) and not self._publishes_directly(
            actor, review, page_id=page.page_id, slug=page.slug
        ):
            draft = _draft_from_page(page, summary="", tags=(), body=text)
            return self._propose(actor, page.key, ContributionKind.NOTE, draft, page, page.revision, "", review)
        self._require_review_confirmed(actor, review, confirm_review, page_id=page.page_id)
        stored = self._repository.add_note(
            page, body=text, actor=actor, limits=self._limits_for(actor), now=self._clock(),
            command_outcome=_confirming(command_outcome, review),
        )
        if stored.page_id != page.page_id:
            # The store follows a merge that committed after our initial read.
            page = self._existing_page(actor, page.reference())
        return WriteResult(page=page, note=stored, review_kinds=review)

    def archive(
        self, actor: KnowledgeActor, reference: str, *, base_revision: int, reason: str,
        command_outcome: Optional[CommandOutcome] = None,
    ) -> WriteResult:
        page = self._existing_page(actor, reference)
        if page.status is PageStatus.ARCHIVED:
            raise KnowledgeError(CODE_INVALID, f"{page.reference()} is already archived.")
        if page.revision != base_revision:
            raise KnowledgeError(
                CODE_CONFLICT,
                f"{page.reference()} is at revision {page.revision}, not {base_revision}. Read it again first.",
                {"page_id": page.page_id, "current_revision": page.revision},
            )
        summary = (reason or "").strip()[: self._limits.max_summary_chars]
        if not summary:
            raise KnowledgeError(CODE_INVALID, "Say why the page should be archived.")
        # The reason goes into the page's history, so it is checked like page text.
        review = self._check_content(actor, page.key, (summary,), page_id=page.page_id, action=WriteAction.ARCHIVE)
        # Archiving changes status only and keeps the stored body untouched, so
        # older pages with legacy or invalid design front matter stay archivable (C07).
        draft = _draft_from_page(page)
        direct_summary = self._direct_summary(actor, page.key, review, ChangeKind.ARCHIVE, summary, page_id=page.page_id)
        if direct_summary is None:
            return self._propose(actor, page.key, ContributionKind.ARCHIVE, draft, page, base_revision, summary, review)
        summary = direct_summary
        self._require_review_confirmed(actor, review, False, page_id=page.page_id)
        changed = self._repository.apply_page_change(
            self._change(page.key, base_revision, draft, PageStatus.ARCHIVED, ChangeKind.ARCHIVE, summary, actor),
            limits=self._limits_for(actor),
            now=self._clock(),
            command_outcome=command_outcome,
        )
        self._maybe_notify_revision_milestone(changed)
        return WriteResult(page=changed)

    # -- contributions -----------------------------------------------------------------

    def list_contributions(
        self, actor: KnowledgeActor, *, status: Optional[ContributionStatus] = ContributionStatus.PENDING, limit: int = 20
    ) -> list[KnowledgeContribution]:
        """The actor's own person's contributions; nobody lists another person's."""

        self._require_enabled()
        if not actor.work_person_id:
            return []
        return self._repository.list_contributions(
            team_id=actor.team_id,
            owner_person_id=actor.work_person_id,
            status=status,
            limit=min(max(int(limit or 20), 1), 100),
        )

    def browse_contributions(
        self, actor: KnowledgeActor, *, limit: int = 20, offset: int = 0
    ) -> tuple[list[KnowledgeContribution], int]:
        """One page of the actor's own pending contributions, with the full total.

        Pagination happens in the store so older proposals remain reachable
        when a person has more than one curator batch waiting for review.
        """

        self._require_enabled()
        if not actor.work_person_id:
            return [], 0
        contributions = self._repository.list_contributions(
            team_id=actor.team_id,
            owner_person_id=actor.work_person_id,
            status=ContributionStatus.PENDING,
            limit=min(max(int(limit), 1), _BROWSE_PAGE_LIMIT),
            offset=max(int(offset), 0),
        )
        return contributions, self.count_pending_contributions(actor)

    def count_pending_contributions(self, actor: KnowledgeActor) -> int:
        """How many of the actor's own person's contributions still wait (0 for work for nobody)."""

        self._require_enabled()
        if not actor.work_person_id:
            return 0
        return self._repository.count_contributions(
            team_id=actor.team_id, owner_person_id=actor.work_person_id, status=ContributionStatus.PENDING
        )

    def get_contribution(self, actor: KnowledgeActor, contribution_id: str, *, action: str = PRIVATE_READ) -> KnowledgeContribution:
        self._require_enabled()
        contribution = self._repository.get_contribution(contribution_id)
        if (
            contribution is None
            or contribution.team_id != actor.team_id
            or not private_access(
                person_id=actor.work_person_id or None,
                owner_id=contribution.owner_person_id,
                resource_type=RESOURCE_KNOWLEDGE_CONTRIBUTION,
                resource_id=contribution_id,
                action=action,
            ).allowed
        ):
            # The same answer for "missing", "another team's", and "someone else's", so ids reveal nothing.
            raise KnowledgeError(CODE_NOT_FOUND, f"There is no contribution {contribution_id} for this person.")
        return contribution

    def effective_contribution_topic(
        self,
        contribution: KnowledgeContribution,
        current: Optional[KnowledgePage],
        *,
        merging_into_existing: bool = False,
    ) -> str:
        """Resolve the topic path a contribution applies when merged with ``current``.

        Keeps ``current.topic_path`` when the contribution does not intend to
        overwrite or clear an existing topic:
        - archive and note contributions never change page metadata;
        - an edit whose ``topic_path`` matches its ``base_revision`` did not
          change the page's topic, so a topic added on a later revision stays;
        - a proposed new page with no topic merged into an existing page keeps
          that page's current topic unless the reviewer supplies a new one.
        """

        if current is None:
            return contribution.topic_path
        if contribution.kind in (ContributionKind.ARCHIVE, ContributionKind.NOTE):
            return current.topic_path
        if contribution.kind is ContributionKind.EDIT:
            base_rev = (
                self._repository.get_revision(current.page_id, contribution.base_revision)
                if contribution.base_revision > 0
                else None
            )
            if base_rev is not None and contribution.topic_path == base_rev.topic_path:
                return current.topic_path
        elif (
            contribution.kind is ContributionKind.CREATE
            and merging_into_existing
            and not contribution.topic_path
        ):
            return current.topic_path
        return contribution.topic_path

    def publish_contribution(
        self,
        actor: KnowledgeActor,
        contribution_id: str,
        *,
        draft: Optional[DraftInput] = None,
        base_revision: int = 0,
        note: Optional[str] = None,
        page: str = "",
        command_outcome: Optional[CommandOutcome] = None,
    ) -> WriteResult:
        """Publish one pending contribution to the team space, optionally as an edited version.

        Only in work for the contribution's person (the curator's run for that
        person) or by that person. Blocked content is refused again; review
        flags are the reviewer's decision.

        Only reviewed page content reaches the team, and nothing written about
        the review: the team history gets a fixed entry from trusted code
        (``PUBLISHED_AFTER_REVIEW``), never the proposal's own change summary
        or the reviewer's description of it (live privacy tests 2026-10-10:
        reviewers' summaries said which kinds of private detail they removed).
        A proposed new page is published under the reviewer's ``page`` name.
        Without one, the person whose proposal it is publishes it under the
        proposed name, which the Knowledge page shows beside every proposal,
        so links between pages an agent proposed together keep working (owner's
        decision 2026-12-08). The curator, which may rewrite a title to remove
        private details, publishes under a name made from its reviewed title
        unless it repeats the proposed name.

        An omitted note publishes the proposed text; an explicitly empty note
        is refused. An archive changes only status and keeps the current page's
        content, guarded by the reviewer's base revision. Edit fields are refused
        for an archive so publishing cannot replace newer text with its old snapshot.
        """

        contribution = self._pending(actor, contribution_id)
        if contribution.kind is ContributionKind.ARCHIVE and draft is not None:
            raise KnowledgeError(
                CODE_INVALID, "An archive changes only the page's status. Publish without edited page fields."
            )
        key = PageKey(contribution.team_id, KnowledgeSpace.TEAM, "", contribution.slug)
        proposed = DraftInput(
            title=contribution.title,
            body=contribution.body,
            summary=contribution.summary,
            page_type=contribution.page_type,
            tags=list(contribution.tags),
            topic_path=contribution.topic_path,
        )
        chosen = _merge_inputs(proposed, draft)
        raw_reference = key.reference()
        if page and contribution.kind is not ContributionKind.CREATE:
            raise KnowledgeError(CODE_INVALID, "Only a proposed new page can be published under another name.")
        if contribution.kind is ContributionKind.CREATE:
            raw_reference = _new_page_reference(actor, page, key, chosen.title)
        metadata = (raw_reference, chosen.topic_path or "", *(str(tag) for tag in chosen.tags or ()))
        self._require_not_blocked(actor, metadata, page_id=contribution.page_id)
        if contribution.kind is ContributionKind.CREATE:
            key = self.page_key(actor, raw_reference)
            if key.space is not KnowledgeSpace.TEAM:
                raise KnowledgeError(CODE_INVALID, "A contribution is published to a team page.")
        current = self._repository.get_page(key)
        if contribution.kind is ContributionKind.NOTE:
            if current is None:
                raise KnowledgeError(CODE_NOT_FOUND, f"{key.reference()} no longer exists; reject this note.")
            _require_not_saved_ask_page(
                current,
                detail="Saved Ask conversation pages are read-only and cannot receive notes.",
            )
            text = (contribution.body if note is None else note).strip()
            if not text:
                raise KnowledgeError(CODE_INVALID, "The note is empty.")
            if len(text) > self._limits.max_note_chars:
                raise KnowledgeError(
                    CODE_INVALID,
                    f"The note has {len(text)} characters; the limit is {self._limits.max_note_chars}. Shorten it.",
                )
            self._require_not_blocked(actor, (text,), page_id=current.page_id, action=WriteAction.NOTE)
            stored = self._repository.add_note(
                current, body=text, actor=actor, limits=None, now=self._clock(), contribution_id=contribution_id,
                command_outcome=command_outcome,
            )
            if stored.page_id != current.page_id:
                current = self._existing_page(actor, current.reference())
            return WriteResult(page=current, note=stored)
        status = PageStatus.ARCHIVED if contribution.kind is ContributionKind.ARCHIVE else PageStatus.ACTIVE
        # A proposed new page whose name someone took meanwhile is published as an
        # edit when the reviewer names the revision they merged it into.
        if contribution.kind is ContributionKind.CREATE and not (current is not None and base_revision):
            revision = 0
            kind = ChangeKind.CREATE
        else:
            if current is None:
                raise KnowledgeError(CODE_NOT_FOUND, f"{key.reference()} no longer exists; reject this contribution.")
            revision = int(base_revision or contribution.base_revision)
            kind = ChangeKind.ARCHIVE if contribution.kind is ContributionKind.ARCHIVE else ChangeKind.EDIT
        if kind is ChangeKind.ARCHIVE:
            assert current is not None
            # The proposal's text is a review snapshot, never an archive edit.
            # A future revision must not become valid after we copy older text.
            # The store checks again inside its transaction for later writers.
            if current.revision != revision:
                raise KnowledgeError(
                    CODE_CONFLICT,
                    f"{key.reference()} is at revision {current.revision}, not {revision}. Read it again first.",
                    {"page_id": current.page_id, "current_revision": current.revision},
                )
            page_draft = _draft_from_page(current)
        else:
            if current is not None:
                _require_not_saved_ask_page(
                    current,
                    detail="Saved Ask conversation pages are read-only and cannot be edited.",
                )
            if draft is None or draft.topic_path is None:
                effective_topic = self.effective_contribution_topic(
                    contribution,
                    current,
                    merging_into_existing=(
                        contribution.kind is ContributionKind.CREATE
                        and current is not None
                        and bool(base_revision)
                    ),
                )
                chosen = DraftInput(
                    title=chosen.title,
                    body=chosen.body,
                    summary=chosen.summary,
                    page_type=chosen.page_type,
                    tags=chosen.tags,
                    topic_path=effective_topic,
                )
            page_draft = self._draft(
                chosen,
                current if kind is not ChangeKind.CREATE else None,
                space=key.space,
            )
            _require_no_saved_ask_metadata(
                page_draft,
                space=key.space.value,
                current=current if kind is not ChangeKind.CREATE else None,
                raw_body=chosen.body or "",
            )
        summary = PUBLISHED_AFTER_REVIEW[kind]
        self._require_not_blocked(
            actor, _page_texts(key, page_draft), page_id=current.page_id if current else ""
        )
        published = self._repository.apply_page_change(
            self._change(key, revision, page_draft, status, kind, summary, actor, contribution_id=contribution_id),
            limits=None,
            now=self._clock(),
            command_outcome=command_outcome,
        )
        self._maybe_notify_revision_milestone(published)
        return WriteResult(page=published)

    def reject_contribution(self, actor: KnowledgeActor, contribution_id: str, *, reason: str) -> KnowledgeContribution:
        contribution = self._pending(actor, contribution_id)
        text = (reason or "").strip()
        if not text:
            raise KnowledgeError(CODE_INVALID, "Say why the contribution is rejected.")
        self._require_not_blocked(actor, (text,), page_id=contribution.page_id, action=WriteAction.DECIDE)
        return self._repository.decide_contribution(
            contribution_id, status=ContributionStatus.REJECTED, actor=actor, reason=text, now=self._clock()
        )

    def withdraw_contribution(
        self, actor: KnowledgeActor, contribution_id: str, *, command_outcome: Optional[CommandOutcome] = None
    ) -> KnowledgeContribution:
        self._pending(actor, contribution_id)
        return self._repository.decide_contribution(
            contribution_id, status=ContributionStatus.WITHDRAWN, actor=actor, reason="withdrawn", now=self._clock(),
            command_outcome=command_outcome,
        )

    def _pending(self, actor: KnowledgeActor, contribution_id: str) -> KnowledgeContribution:
        contribution = self.get_contribution(actor, contribution_id, action=PRIVATE_UPDATE)
        if contribution.status is not ContributionStatus.PENDING:
            raise KnowledgeError(
                CODE_NOT_PENDING, f"Contribution {contribution_id} is already {contribution.status.value}."
            )
        return contribution

    # -- curation ----------------------------------------------------------------------
    #
    # Tools under fn:knowledge_curation (tool set knowledge_review: the curator
    # and people, never the team lead). Decisions carry no write limits: the
    # curator is the guard the limits report to.

    def revert(
        self, actor: KnowledgeActor, reference: str, *, to_revision: int, base_revision: int, reason: str,
        command_outcome: Optional[CommandOutcome] = None,
    ) -> WriteResult:
        """Make an earlier revision current again, as a new revision."""

        page = self._existing_page(actor, reference)
        _require_not_saved_ask_page(
            page,
            detail="Saved Ask conversation pages are read-only and cannot be reverted.",
        )
        if self._needs_contribution(actor, page.key):
            raise KnowledgeError(
                CODE_SCOPE,
                "In work for a person, propose team changes with knowledge_write. "
                "Direct team reverts belong to the curator's team maintenance run.",
            )
        snapshot = self._repository.get_revision(page.page_id, int(to_revision))
        if snapshot is None or snapshot.revision >= page.revision:
            raise KnowledgeError(CODE_INVALID, f"{page.reference()} has no earlier revision {to_revision}.")
        summary = " ".join((reason or "").split())[: self._limits.max_summary_chars]
        if not summary:
            raise KnowledgeError(CODE_INVALID, "Say why the page is reverted.")
        _validate_revert_body_design(snapshot.revision, snapshot.body)
        _validate_revert_body_components(
            snapshot.revision, snapshot.body, existing_bodies=(page.body,)
        )
        topic_preserved = bool(not snapshot.topic_path and page.topic_path)
        draft = _draft_from_revision(
            snapshot,
            topic_path=page.topic_path if topic_preserved else snapshot.topic_path,
        )
        _require_no_saved_ask_metadata(
            draft,
            space=page.space.value,
            current=page,
            raw_body=snapshot.body,
        )
        self._require_not_blocked(actor, (draft.title, draft.summary, draft.body, summary), page_id=page.page_id)
        # A review explanation may contain private facts. Team history records
        # only the restored revision; personal history may keep its own reason.
        history_summary = f"Reverted to revision {snapshot.revision}"
        if page.space is KnowledgeSpace.PERSONAL:
            history_summary += f": {summary}"
        changed = self._repository.apply_page_change(
            self._change(
                page.key, base_revision, draft, PageStatus.ACTIVE, ChangeKind.REVERT,
                history_summary, actor,
            ),
            limits=None,
            now=self._clock(),
            command_outcome=command_outcome,
        )
        self._maybe_notify_revision_milestone(changed)
        return WriteResult(page=changed, topic_preserved=topic_preserved)

    def merge(
        self,
        actor: KnowledgeActor,
        source_reference: str,
        target_reference: str,
        draft: DraftInput,
        *,
        base_revision: int,
        source_revision: int,
        confirm_review: bool = False,
        command_outcome: Optional[CommandOutcome] = None,
    ) -> MergeResult:
        """Merge the source page into the target: one page, and the source's name leads to it.

        ``draft.body`` is the merged text of both pages; empty title and
        summary keep the target's. Both pages are in the same space. Work for
        a person merges only that person's own pages: team pages are merged
        by the team run for nobody or by people, the same rule as ``revert``.
        Both base revisions are checked, so neither page's newer text is lost.

        In one transaction the target gets the merged text as a new revision,
        the source is archived with every revision kept, and the source's
        name becomes a redirect to the target (``knowledge_redirects``). Both
        history entries are fixed text from trusted code naming the other
        page, never the caller's words (the ``PUBLISHED_AFTER_REVIEW`` rule).
        Open notes on the source move to the target, and pending contributions
        for the source are pointed at the target. Agents cannot merge a frozen
        page; a merge is ordinary content, so a freeze applies to it.
        """

        self._require_enabled()
        self._require_not_blocked(actor, (source_reference, target_reference), page_id="", action=WriteAction.MERGE)
        source = self._existing_page(actor, source_reference)
        target = self._existing_page(actor, target_reference)
        _require_not_saved_ask_page(
            source,
            detail="Saved Ask conversation pages are read-only and cannot be merged.",
        )
        _require_not_saved_ask_page(
            target,
            detail="Saved Ask conversation pages are read-only and cannot be merged.",
        )
        self._require_mergeable(actor, source, target)
        for page, revision in ((target, base_revision), (source, source_revision)):
            if page.revision != int(revision):
                raise KnowledgeError(
                    CODE_CONFLICT,
                    f"{page.reference()} is at revision {page.revision}, not {revision}. Read both pages again "
                    "and merge their current text.",
                    {"page_id": page.page_id, "current_revision": page.revision},
                )
        if not (draft.body or "").strip():
            raise KnowledgeError(CODE_INVALID, "Send the merged text of both pages as body.")
        effective_merge_topic = (
            draft.topic_path
            if draft.topic_path is not None
            else (source.topic_path if (not target.topic_path and source.topic_path) else None)
        )
        merged = self._draft(
            DraftInput(
                title=draft.title,
                body=draft.body,
                summary=draft.summary,
                topic_path=effective_merge_topic,
            ),
            target,
            space=target.space,
            extra_existing_bodies=(source.body,),
        )
        _require_no_saved_ask_metadata(
            merged,
            space=target.space.value,
            current=target,
            raw_body=draft.body or "",
        )
        review = self._check_content(
            actor, target.key, _page_texts(target.key, merged), page_id=target.page_id, action=WriteAction.MERGE
        )
        self._require_review_confirmed(actor, review, confirm_review, page_id=target.page_id)
        kept = _draft_from_page(source)
        source_entry = f"Merged into {merged.title} ({target.reference()})"
        target_entry = f"Merged {source.title} ({source.reference()}) into this page"
        stored_source, stored_target = self._repository.merge_pages(
            PageMerge(
                source=self._change(
                    source.key, source.revision, kept, PageStatus.ARCHIVED, ChangeKind.MERGE, source_entry, actor
                ),
                target=self._change(
                    target.key, target.revision, merged, PageStatus.ACTIVE, ChangeKind.MERGE, target_entry, actor
                ),
                refuse_frozen=actor.is_agent,
            ),
            now=self._clock(),
            command_outcome=command_outcome,
        )
        self._maybe_notify_revision_milestone(stored_source)
        self._maybe_notify_revision_milestone(stored_target)
        return MergeResult(source=stored_source, target=stored_target, review_kinds=review)

    def _require_mergeable(self, actor: KnowledgeActor, source: KnowledgePage, target: KnowledgePage) -> None:
        if source.page_id == target.page_id:
            raise KnowledgeError(CODE_INVALID, f"{source.reference()} and {target.reference()} are the same page.")
        if source.space is not target.space:
            raise KnowledgeError(
                CODE_INVALID,
                "Both pages must be in the same space: merge team pages into team pages and personal pages into "
                "personal pages.",
            )
        if self._needs_contribution(actor, target.key):
            raise KnowledgeError(
                CODE_SCOPE,
                "In work for a person, only that person's own pages can be merged. "
                "Team pages are merged by the curator's team maintenance run.",
            )
        for page in (source, target):
            if page.status is PageStatus.ARCHIVED:
                raise KnowledgeError(
                    CODE_INVALID,
                    f"{page.reference()} is archived; only active pages are merged. Restore it with an edit first "
                    "if it should stay.",
                    {"page_id": page.page_id},
                )

    def freeze(self, actor: KnowledgeActor, reference: str, *, minutes: int) -> KnowledgePage:
        """Stop agent edits to a page for ``minutes`` (1 to a week); notes still work. ``unfreeze`` lifts it."""

        page = self._existing_page(actor, reference)
        _require_not_saved_ask_page(
            page,
            detail="Saved Ask conversation pages are already read-only and cannot be frozen.",
        )
        if int(minutes) < 1:
            raise KnowledgeError(CODE_INVALID, "A freeze lasts at least one minute. Use unfreeze to lift a freeze.")
        until = utc_text(self._clock() + timedelta(minutes=min(int(minutes), MAX_FREEZE_MINUTES)))
        return self._set_freeze(actor, page, until)

    def unfreeze(self, actor: KnowledgeActor, reference: str) -> KnowledgePage:
        """Let agents edit a frozen page again, for example once the pages they fought over are settled."""

        page = self._existing_page(actor, reference)
        _require_not_saved_ask_page(
            page,
            detail="Saved Ask conversation pages are already read-only and cannot be unfrozen.",
        )
        if not page.frozen_until_utc or page.frozen_until_utc <= utc_text(self._clock()):
            raise KnowledgeError(CODE_INVALID, f"{page.reference()} is not frozen.", {"page_id": page.page_id})
        return self._set_freeze(actor, page, None)

    def mark(
        self, actor: KnowledgeActor, reference: str, sensitivity: str, *, record_digest: str,
        command_outcome: Optional[CommandOutcome] = None,
    ) -> KnowledgePage:
        """A person says whether others in a group chat may hear about one of their personal pages.

        The mark is no page text, so it makes no revision (``ua_kernel.memory_sensitivity``). Agents
        mark pages with ``memory_marks`` (``custom_agents.memory_marks``). ``record_digest`` is the one
        shown with the page (``mark_digest``).
        """

        if not actor.is_person:
            raise KnowledgeError(CODE_NOT_ALLOWED, "Agents mark personal pages with memory_marks.")
        key = self.page_key(actor, reference)
        try:
            return self._repository.set_page_sensitivity(
                key, sensitivity, set_by=SET_BY_PERSON, record_digest=record_digest, now=self._clock(),
                command_outcome=command_outcome,
            )
        except ValueError as error:
            raise KnowledgeError(CODE_INVALID, str(error)) from error

    def mark_digest(self, page: KnowledgePage) -> str:
        """What the person is shown of their own page, to send back with ``mark``."""

        return self._repository.page_mark_digest(page)

    def _set_freeze(self, actor: KnowledgeActor, page: KnowledgePage, until: Optional[str]) -> KnowledgePage:
        self._repository.set_frozen_until(page.page_id, until, actor=actor, now=self._clock())
        self._logger.info(
            "Knowledge page freeze changed. event=%s page_id=%s frozen_until=%s actor_kind=%s actor_id=%s",
            "knowledge_page_freeze_set" if until else "knowledge_page_freeze_lifted",
            page.page_id,
            until,
            actor.kind.value,
            actor.actor_id,
        )
        refreshed = self._repository.get_page_by_id(page.page_id)
        assert refreshed is not None
        return refreshed

    def open_notes(self, actor: KnowledgeActor, *, space: str = "team", limit: int = 20) -> list[KnowledgeNote]:
        """Open notes in the team space, or in the actor's own person's space."""

        self._require_enabled()
        chosen = self._readable_spaces(actor, space)
        if len(chosen) != 1:
            raise KnowledgeError(CODE_INVALID, "space must be team or personal.")
        owner = actor.work_person_id if chosen[0] is KnowledgeSpace.PERSONAL else ""
        return self._repository.list_open_notes(
            team_id=actor.team_id, space=chosen[0], owner_person_id=owner, limit=min(max(int(limit or 20), 1), 100)
        )

    def page_references(self, page_ids: Iterable[str]) -> dict[str, str]:
        """Page names for page ids (notes carry only their page's id)."""

        references: dict[str, str] = {}
        for page_id in dict.fromkeys(page_ids):
            page = self._repository.get_page_by_id(page_id)
            references[page_id] = page.reference() if page is not None else ""
        return references

    def resolve_note(self, actor: KnowledgeActor, note_id: str, *, merged: bool) -> None:
        self._require_enabled()
        note = self._repository.get_note(note_id)
        can_resolve = (
            note is not None
            and note.team_id == actor.team_id
            and note.status is NoteStatus.OPEN
            and (
                note.space is KnowledgeSpace.TEAM
                or (bool(actor.work_person_id) and note.owner_person_id == actor.work_person_id)
            )
        )
        if not can_resolve:
            raise KnowledgeError(CODE_NOT_FOUND, f"There is no open note {note_id} you can resolve.")
        status = NoteStatus.RESOLVED if merged else NoteStatus.DISMISSED
        resolved = self._repository.resolve_note(
            note_id, team_id=actor.team_id, status=status, actor=actor, now=self._clock()
        )
        if not resolved:
            raise KnowledgeError(CODE_NOT_FOUND, f"There is no open note {note_id} you can resolve.")

    def activity(self, actor: KnowledgeActor, *, hours: int = 24) -> ActivityReport:
        self._require_enabled()
        now = self._clock()
        return self._repository.activity(
            team_id=actor.team_id, since=now - timedelta(hours=min(max(int(hours or 24), 1), 24 * 30)), now=now, limit=20
        )

    def problems(self, actor: KnowledgeActor, *, stale_days: int = DEFAULT_STALE_DAYS) -> PageProblems:
        self._require_enabled()
        stale_before = self._clock() - timedelta(days=min(max(int(stale_days or DEFAULT_STALE_DAYS), 1), 3650))
        return self._repository.page_problems(team_id=actor.team_id, stale_before=stale_before, limit=50)

    # -- rules -------------------------------------------------------------------------

    def _maybe_notify_revision_milestone(self, page: KnowledgePage) -> None:
        if self._send_notice_once is None:
            return
        notify_revision_milestone_if_needed(
            self._repository,
            page,
            send_notice_once=self._send_notice_once,
            now=self._clock(),
            event_logger=self._logger,
        )

    def _require_enabled(self) -> None:
        if not self._settings.enabled:
            raise KnowledgeError(CODE_DISABLED, "The knowledge base is turned off (agent.knowledge.enabled).")

    @staticmethod
    def _needs_contribution(actor: KnowledgeActor, key: PageKey) -> bool:
        """An agent working for a person proposes team changes; it never makes them."""

        return key.space is KnowledgeSpace.TEAM and actor.is_agent and bool(actor.work_person_id)

    def _direct_summary(
        self,
        actor: KnowledgeActor,
        key: PageKey,
        review: tuple[str, ...],
        change_kind: ChangeKind,
        change_summary: str,
        *,
        page_id: str,
    ) -> Optional[str]:
        """The history entry for a change applied directly, or None when it must be proposed.

        Changes that need no proposal keep their own summary; an agent's team
        change for a person under advance approval gets the fixed entry.
        """

        if not self._needs_contribution(actor, key):
            return change_summary
        if self._publishes_directly(actor, review, page_id=page_id, slug=key.slug):
            return PUBLISHED_WITH_ADVANCE_APPROVAL[change_kind]
        return None

    def _publishes_directly(self, actor: KnowledgeActor, review: tuple[str, ...], *, page_id: str, slug: str) -> bool:
        """Whether a team change an agent makes for a person skips the proposal (advance approval).

        Only without review flags: flagged private details always wait for the
        person or the curator, even with advance approval (owner's decision
        2026-12-08), so a flagged change is proposed without asking the port
        (whose check may record a worker's hand-on). The port is asked only
        here, so writes that need no decision cost no access check.
        """

        if self._may_publish is None or review:
            return False
        if not self._may_publish(actor):
            return False
        self._logger.info(
            "A team knowledge change is applied under the person's advance approval. "
            "event=knowledge_advance_approval_applied agent_type=%s task_id=%s work_id=%s page_id=%s slug=%s",
            actor.agent_type, actor.task_id, actor.work_id, page_id, slug,
        )
        return True

    def _limits_for(self, actor: KnowledgeActor) -> Optional[KnowledgeWriteLimits]:
        return self._limits if actor.is_agent else None

    def _check_content(
        self,
        actor: KnowledgeActor,
        key: PageKey,
        texts: tuple[str, ...],
        *,
        page_id: str,
        action: WriteAction = WriteAction.EDIT,
    ) -> tuple[str, ...]:
        """Refuse blocked content; return review flags for team-bound text."""

        scan = self._require_not_blocked(actor, texts, page_id=page_id, action=action)
        if key.space is not KnowledgeSpace.TEAM:
            return ()
        kinds = set(scan.review_kinds())
        if actor.work_person_id and self._personal_overlap(actor, texts):
            kinds.add(PERSONAL_OVERLAP_KIND)
        return tuple(sorted(kinds))

    def _require_not_blocked(
        self, actor: KnowledgeActor, texts: tuple[str, ...], *, page_id: str, action: WriteAction = WriteAction.EDIT
    ) -> Any:
        scan = self._rules.scan(*texts)
        if scan.is_blocked:
            self._logger.warning(
                "Knowledge write refused for sensitive content. event=knowledge_sensitive_content_refused "
                "kinds=%s actor_kind=%s actor_id=%s agent_type=%s team_id=%s task_id=%s page_id=%s",
                sorted({finding.kind for finding in scan.blocked}),
                actor.kind.value,
                actor.actor_id,
                actor.agent_type,
                actor.team_id,
                actor.task_id,
                page_id,
            )
            self._repository.record_refusal(
                actor, action=action, page_id=page_id, reason=CODE_SENSITIVE, now=self._clock()
            )
            raise KnowledgeError(
                CODE_SENSITIVE,
                scan.blocked_message(),
                {"found": [{"kind": f.kind, "line": f.line, "column": f.column} for f in scan.blocked[:10]]},
            )
        return scan

    def _personal_overlap(self, actor: KnowledgeActor, texts: tuple[str, ...]) -> bool:
        candidate = "\n".join(texts)
        private: list[str] = list(self._personal_texts(actor.work_person_id)) if self._personal_texts else []
        # Exclude genuine saved Ask conversation pages (personal space + strictly valid
        # block + reserved tag) while keeping pre-upgrade tag-only or key-only personal
        # pages in the overlap check (C03, F20).
        private.extend(
            page.body
            for page in self._repository.list_personal_pages_for_overlap(
                team_id=actor.team_id,
                owner_person_id=actor.work_person_id,
                limit=_PERSONAL_PAGES_COMPARED,
            )
            if page.body
        )
        return any(overlaps(candidate, text) for text in private if text)

    def _require_review_confirmed(
        self, actor: KnowledgeActor, review: tuple[str, ...], confirmed: bool, *, page_id: str
    ) -> None:
        """Direct team changes with flagged content: a person confirms; system work cannot."""

        if not review or (actor.is_person and confirmed):
            return
        self._repository.record_refusal(
            actor, action=WriteAction.EDIT, page_id=page_id, reason=CODE_REVIEW_REQUIRED, now=self._clock()
        )
        if actor.is_person:
            message = (
                "This team page change contains " + ", ".join(_kind_label(k) for k in review)
                + ". Everyone on the team will see it. Confirm to save it anyway, or remove those details."
            )
        else:
            message = (
                "Work for nobody cannot put " + ", ".join(_kind_label(k) for k in review)
                + " on team pages. Remove those details and save again."
            )
        raise KnowledgeError(CODE_REVIEW_REQUIRED, message, {"review_kinds": list(review)})

    def _draft(
        self,
        draft: DraftInput,
        current: Optional[KnowledgePage],
        *,
        space: KnowledgeSpace,
        extra_existing_bodies: tuple[str, ...] = (),
    ) -> PageDraft:
        limits = self._limits
        title = " ".join((draft.title or (current.title if current else "")).split())
        body_supplied = bool((draft.body or "").strip())
        body = (draft.body or (current.body if current else "")).strip()
        raw_summary = draft.summary if draft.summary is not None else (current.summary if current else "")
        summary = " ".join(raw_summary.split())
        if not title:
            raise KnowledgeError(CODE_INVALID, "A new page needs a title.")
        if not body:
            raise KnowledgeError(CODE_INVALID, "A page needs text in its body.")
        _check_draft_field_lengths(title=title, summary=summary, body=body, limits=limits)
        if body_supplied:
            _validate_draft_body_design(body)
            existing_bodies = ((current.body,) if current is not None else ()) + extra_existing_bodies
            _validate_draft_body_components(body, existing_bodies=existing_bodies)
        raw_tags = draft.tags if draft.tags is not None else (list(current.tags) if current else [])
        tags = tuple(dict.fromkeys(tag for tag in (slugify(str(t)) for t in raw_tags) if tag))
        if len(tags) > limits.max_tags:
            raise KnowledgeError(CODE_INVALID, f"A page may have at most {limits.max_tags} tags.")
        page_type = _page_type(draft.page_type) if draft.page_type else (current.page_type if current else DEFAULT_PAGE_TYPE.value)
        if draft.topic_path is not None:
            try:
                topic_path = normalize_topic_path(space, draft.topic_path)
            except ValueError as exc:
                raise KnowledgeError(CODE_INVALID, str(exc)) from exc
        else:
            topic_path = current.topic_path if current is not None else ""
        return PageDraft(
            title=title,
            page_type=page_type,
            summary=summary,
            tags=tags,
            body=body,
            topic_path=topic_path,
        )

    def _change(
        self,
        key: PageKey,
        base_revision: int,
        draft: PageDraft,
        status: PageStatus,
        change_kind: ChangeKind,
        change_summary: str,
        actor: KnowledgeActor,
        *,
        contribution_id: str = "",
    ) -> PageChange:
        fp_parts = [draft.title, draft.page_type, draft.summary, " ".join(draft.tags), draft.body, status.value]
        if draft.topic_path:
            # Include topic_path only when non-empty so stored fingerprints of pre-upgrade uncategorized pages stay valid.
            fp_parts.append(draft.topic_path)
        return PageChange(
            key=key,
            base_revision=int(base_revision),
            draft=draft,
            status=status,
            change_kind=change_kind,
            change_summary=" ".join((change_summary or "").split())[: self._limits.max_summary_chars],
            actor=actor,
            link_targets=link_targets(key.space, draft.body),
            fingerprint=text_fingerprint(*fp_parts),
            contribution_id=contribution_id,
        )

    def _propose(
        self,
        actor: KnowledgeActor,
        key: PageKey,
        kind: ContributionKind,
        draft: PageDraft,
        current: Optional[KnowledgePage],
        base_revision: int,
        change_summary: str,
        review: tuple[str, ...],
        *,
        write_key: Optional[KnowledgeWriteKey] = None,
    ) -> WriteResult:
        contribution = KnowledgeContribution(
            contribution_id=new_id(CONTRIBUTION_ID_PREFIX),
            team_id=key.team_id,
            owner_person_id=actor.work_person_id,
            kind=kind,
            page_id=current.page_id if current else "",
            slug=key.slug,
            base_revision=int(base_revision),
            title=draft.title,
            page_type=draft.page_type,
            summary=draft.summary,
            tags=draft.tags,
            body=draft.body,
            change_summary=" ".join((change_summary or "").split())[: self._limits.max_summary_chars],
            review_kinds=review,
            topic_path=draft.topic_path,
            status=ContributionStatus.PENDING,
            actor_kind=actor.kind.value,
            actor_id=actor.actor_id,
            actor_agent_type=actor.agent_type,
            task_id=actor.task_id,
            work_id=actor.work_id,
            created_at_utc="",
            decided_at_utc=None,
            decided_by_kind="",
            decided_by_id="",
            decision_reason="",
            published_revision=0,
        )
        stored = self._repository.add_contribution(
            contribution, limits=self._limits_for(actor), now=self._clock(), write_key=write_key
        )
        receipt = self._write_receipt(actor, write_key)
        return WriteResult(page=current, contribution=stored, review_kinds=review, receipt=receipt)


def _body_too_long_hint(body: str) -> str:
    if "data:image/" in body.lower():
        return (
            "Embedded images count toward the page limit. "
            "Use a smaller image or split the page into smaller linked pages."
        )
    return "Split the page into smaller linked pages."


def _check_draft_field_lengths(
    *, title: str, summary: str, body: str, limits: KnowledgeWriteLimits
) -> None:
    for label, value, maximum in (
        ("title", title, limits.max_title_chars),
        ("summary", summary, limits.max_summary_chars),
        ("body", body, limits.max_body_chars),
    ):
        if len(value) > maximum:
            hint = _body_too_long_hint(value) if label == "body" else "Shorten it."
            raise KnowledgeError(
                CODE_INVALID,
                f"The {label} has {len(value)} characters; the limit is {maximum}. {hint}",
            )


def _validate_draft_body_design(body: str) -> None:
    try:
        validate_page_design(body)
    except DesignValidationError as exc:
        raise KnowledgeError(CODE_INVALID, str(exc)) from exc


def _validate_draft_body_components(
    body: str, *, existing_bodies: tuple[str, ...] = ()
) -> None:
    try:
        validate_ua_component_fences(body, existing_bodies=existing_bodies)
    except ComponentValidationError as exc:
        raise KnowledgeError(CODE_INVALID, str(exc)) from exc


def _validate_revert_body_design(revision: int, body: str) -> None:
    """Refuse reverting to an earlier revision whose ``design:`` block is invalid (C07, C28)."""
    try:
        validate_page_design(body)
    except DesignValidationError as exc:
        raise KnowledgeError(
            CODE_INVALID,
            f"Revision {revision} has an invalid page design ({exc}). "
            "Edit the page instead to fix its design block.",
        ) from exc


def _validate_revert_body_components(
    revision: int, body: str, *, existing_bodies: tuple[str, ...] = ()
) -> None:
    """Refuse reverting to an earlier revision that introduces an invalid ``ua-*`` block (C47)."""
    try:
        validate_ua_component_fences(body, existing_bodies=existing_bodies)
    except ComponentValidationError as exc:
        raise KnowledgeError(
            CODE_INVALID,
            f"Revision {revision} has an invalid visual block ({exc}). "
            "Edit the page instead to fix the block.",
        ) from exc


def _normalize_line_endings(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\r", "\n")


def _has_saved_ask_tags(tags: Iterable[str]) -> bool:
    return any(tag in SAVED_ASK_CONVERSATION_TAGS for tag in tags)


def _is_saved_ask_page(page: KnowledgePage) -> bool:
    """One saved Ask conversation definition everywhere: personal space + valid block + reserved tag (F3, F20)."""
    return is_saved_ask_conversation_page(
        space=page.space.value,
        body=page.body,
        tags=page.tags,
    )


def _require_not_saved_ask_page(page: KnowledgePage, *, detail: str) -> None:
    if _is_saved_ask_page(page):
        raise KnowledgeError(CODE_NOT_ALLOWED, detail, {"page_id": page.page_id})


def _require_no_saved_ask_metadata(
    draft: PageDraft,
    *,
    space: str = "",
    current: Optional[KnowledgePage] = None,
    raw_body: str = "",
) -> None:
    if space and is_saved_ask_conversation_page(space=space, body=draft.body, tags=draft.tags):
        raise KnowledgeError(
            CODE_NOT_ALLOWED,
            "Saved Ask conversation metadata can only be created when saving an Ask conversation.",
        )
    existing_reserved_tags = (
        frozenset(current.tags).intersection(SAVED_ASK_CONVERSATION_TAGS)
        if current is not None
        else frozenset()
    )
    added_reserved = [
        tag for tag in draft.tags if tag in SAVED_ASK_CONVERSATION_TAGS and tag not in existing_reserved_tags
    ]
    if added_reserved:
        raise KnowledgeError(
            CODE_NOT_ALLOWED,
            f"The '{ASK_CONVERSATION_TAG}' and '{ASK_CONVERSATION_PART_TAG}' tags are reserved "
            "for saved Ask conversations.",
        )
    has_draft_block = is_saved_ask_conversation_body(draft.body)
    has_raw_block = bool(raw_body) and is_saved_ask_conversation_body(raw_body)
    if has_draft_block or has_raw_block:
        # Allow editing a pre-upgrade ordinary page that already had a top-level
        # ask_conversation: front-matter key as long as its leading front-matter
        # block stays identical (or is removed) and never becomes a saved Ask page (F3).
        pre_upgrade_unchanged = (
            current is not None
            and not _is_saved_ask_page(current)
            and is_saved_ask_conversation_body(current.body)
            and extract_leading_front_matter_raw(draft.body) == extract_leading_front_matter_raw(current.body)
            and (
                not raw_body
                or extract_leading_front_matter_raw(raw_body) == extract_leading_front_matter_raw(current.body)
            )
        )
        if not pre_upgrade_unchanged:
            raise KnowledgeError(
                CODE_NOT_ALLOWED,
                "Saved Ask conversation metadata can only be created when saving an Ask conversation.",
            )


def _saved_ask_unchanged_restore_draft(current: KnowledgePage, draft: DraftInput) -> PageDraft:
    """Allow restoring an archived saved Ask page only when every stored field stays identical (C05, C20)."""
    title = " ".join(draft.title.split()) if draft.title else current.title
    current_body = _normalize_line_endings(current.body)
    body = _normalize_line_endings(draft.body).strip() if (draft.body or "").strip() else current_body
    summary = (
        " ".join(draft.summary.split())
        if draft.summary is not None
        else current.summary
    )
    page_type = (
        draft.page_type.strip().lower()
        if draft.page_type
        else current.page_type
    )
    tags = (
        tuple(dict.fromkeys(tag for tag in (slugify(str(t)) for t in draft.tags) if tag))
        if draft.tags is not None
        else current.tags
    )
    if (
        title != current.title
        or body != current_body
        or summary != current.summary
        or page_type != current.page_type
        or tags != current.tags
        or (draft.topic_path is not None and draft.topic_path.strip() != current.topic_path)
    ):
        raise KnowledgeError(
            CODE_NOT_ALLOWED,
            "Saved Ask conversation pages are read-only and cannot be edited. "
            "You can restore an archived conversation without changing its content.",
            {"page_id": current.page_id},
        )
    return _draft_from_page(current)


def _draft_from_page(
    page: KnowledgePage,
    *,
    body: Optional[str] = None,
    summary: Optional[str] = None,
    tags: Optional[tuple[str, ...]] = None,
) -> PageDraft:
    return PageDraft(
        title=page.title,
        page_type=page.page_type,
        summary=page.summary if summary is None else summary,
        tags=page.tags if tags is None else tags,
        body=page.body if body is None else body,
        topic_path=page.topic_path,
    )


def _draft_from_revision(revision: KnowledgeRevision, *, topic_path: Optional[str] = None) -> PageDraft:
    return PageDraft(
        title=revision.title,
        page_type=revision.page_type,
        summary=revision.summary,
        tags=revision.tags,
        body=revision.body,
        topic_path=revision.topic_path if topic_path is None else topic_path,
    )


def _page_matches_active_draft(current: KnowledgePage, page_draft: PageDraft) -> bool:
    return (
        current.status is PageStatus.ACTIVE
        and current.title == page_draft.title
        and current.page_type == page_draft.page_type
        and current.summary == page_draft.summary
        and current.tags == page_draft.tags
        and current.body == page_draft.body
        and current.topic_path == page_draft.topic_path
    )


def _validate_saved_ask_tags(tags: tuple[str, ...], meta: AskConversationMeta) -> None:
    """Enforce C09: Part 1 carries ``ask-conversation``; Parts 2..N carry ``ask-conversation-part``."""
    is_continuation = meta.part is not None and meta.part >= 2
    expected = ASK_CONVERSATION_PART_TAG if is_continuation else ASK_CONVERSATION_TAG
    forbidden = ASK_CONVERSATION_TAG if is_continuation else ASK_CONVERSATION_PART_TAG
    if expected not in tags or forbidden in tags:
        raise KnowledgeError(
            CODE_INVALID,
            f"Saved Ask conversation part must carry the '{expected}' tag and not '{forbidden}'.",
        )


def _space(value: str) -> Optional[KnowledgeSpace]:
    try:
        return KnowledgeSpace((value or "").strip().lower())
    except ValueError:
        return None


def _page_type(value: str) -> str:
    try:
        return PageType((value or "").strip().lower()).value
    except ValueError as exc:
        raise KnowledgeError(
            CODE_INVALID, f"page_type must be one of: {', '.join(t.value for t in PageType)}."
        ) from exc


_GENERATED_ASK_THREAD_ID_RE = re.compile(r"^ask_[0-9a-f]{16}$")


def _mask_saved_ask_front_matter_thread_id(body: str, meta: AskConversationMeta) -> str:
    """Mask only a generated ``ask_<16hex>`` ``thread_id`` inside the validated leading front matter.

    Replaces the value in place on its existing line so 1-based body line numbers
    reported by sensitive-content refusals stay exact for C06/C32 redaction retries.
    """

    if not _GENERATED_ASK_THREAD_ID_RE.fullmatch(meta.thread_id):
        return body
    lines = body.splitlines(keepends=True)
    if not lines or lines[0].rstrip("\r\n").strip() != "---":
        return body
    quoted = json.dumps(meta.thread_id, ensure_ascii=False)
    for idx in range(1, len(lines)):
        line = lines[idx]
        if line.rstrip("\r\n").strip() == "---":
            break
        stripped = line.lstrip(" \t")
        if stripped.startswith("thread_id:"):
            prefix_len = len(line) - len(stripped)
            key_end = prefix_len + len("thread_id:")
            rest = line[key_end:]
            ending = "\n" if rest.endswith("\n") else ""
            raw_value = rest.rstrip("\r\n").strip()
            if raw_value in (meta.thread_id, quoted, f"'{meta.thread_id}'"):
                lines[idx] = f'{line[:key_end]} "ask_system_id"{ending}'
                return "".join(lines)
    return body


def _saved_ask_page_texts(
    key: PageKey, draft: PageDraft, meta: AskConversationMeta
) -> tuple[str, ...]:
    """Return every text field of a validated saved Ask page with only its generated ``thread_id`` masked."""

    masked_body = _mask_saved_ask_front_matter_thread_id(draft.body, meta)
    return (key.slug, draft.topic_path, draft.title, draft.summary, masked_body, *draft.tags)


def _page_texts(key: PageKey, draft: PageDraft) -> tuple[str, ...]:
    """Every stored page text field, including normalized names, topic path and tags.

    Both direct writes and publication scan these fields so adding metadata
    cannot provide a second way to store prohibited content.
    """

    return (key.slug, draft.topic_path, draft.title, draft.summary, draft.body, *draft.tags)


def _new_page_reference(actor: KnowledgeActor, page: str, proposed: PageKey, title: str) -> str:
    """Where a proposed new page is published (``publish_contribution`` docstring).

    The reviewer's explicit ``page``; else the proposed name when the person
    decides; else the reviewed title. A title is always a name, even when it
    contains a slash: only an explicit page argument can name a space.
    """

    if page:
        return _team_reference(page)
    if actor.is_person:
        return proposed.reference()
    return f"{KnowledgeSpace.TEAM.value}/{title}"


def _team_reference(name: str) -> str:
    """An explicit page reference, with ``team/`` optional for a bare name."""

    text = (name or "").strip()
    return text if text.startswith(f"{KnowledgeSpace.TEAM.value}/") or "/" in text else f"{KnowledgeSpace.TEAM.value}/{text}"


def _merge_inputs(proposed: DraftInput, override: Optional[DraftInput]) -> DraftInput:
    if override is None:
        return proposed
    return DraftInput(
        title=override.title or proposed.title,
        body=override.body or proposed.body,
        summary=override.summary if override.summary is not None else proposed.summary,
        page_type=override.page_type or proposed.page_type,
        tags=override.tags if override.tags is not None else proposed.tags,
        topic_path=override.topic_path if override.topic_path is not None else proposed.topic_path,
    )


_KIND_LABELS = {
    "email_address": "email addresses",
    "phone_number": "phone numbers",
    "street_address": "street addresses",
    "birth_date": "birth dates",
    PERSONAL_OVERLAP_KIND: "text from the person's own memories or personal pages",
}


def _kind_label(kind: str) -> str:
    return _KIND_LABELS.get(kind, kind.replace("_", " "))


__all__ = [
    "DraftInput",
    "KnowledgeService",
    "MAX_FREEZE_MINUTES",
    "MergeResult",
    "PERSONAL_OVERLAP_KIND",
    "PUBLISHED_WITH_ADVANCE_APPROVAL",
    "PageLink",
    "PageView",
    "WriteResult",
]


def _confirming(outcome: Optional[CommandOutcome], review: tuple[str, ...]) -> Optional[CommandOutcome]:
    """``outcome``, whose stored receipt also names the review kinds the person confirmed (``ConfirmedChange``)."""

    if outcome is None:
        return None
    reply_for = outcome.reply_for
    return replace(outcome, reply_for=lambda result: reply_for(ConfirmedChange(result, review)))


def knowledge_service_for(
    repository: KnowledgeRepository,
    *,
    settings: KnowledgeSettings,
    personal_memory: Any = None,
    send_notice_once: Optional[NoticeSender] = None,
    may_publish: Optional[MayPublish] = None,
    logger: Optional[logging.Logger] = None,
) -> KnowledgeService:
    """The knowledge service on a store, with a person's memories for the overlap check.

    One builder for agents' tools (``custom_tools.providers.knowledge.knowledge_service``)
    and the team services' people's commands (``team_services.knowledge``), so both apply
    the same settings. ``personal_memory`` is the pinned memory store, or None.
    ``may_publish`` decides advance approval for agents (None: agents always propose).
    """

    def personal_texts(person_id: str) -> list[str]:
        if personal_memory is None:
            return []
        return [fact.fact_text for fact in personal_memory.list_usermem(canonical_user_id=person_id)]

    return KnowledgeService(
        repository,
        settings=settings,
        personal_texts=personal_texts,
        send_notice_once=send_notice_once,
        may_publish=may_publish,
        logger=logger,
    )

