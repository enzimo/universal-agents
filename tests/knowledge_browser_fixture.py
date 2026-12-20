"""Test-only Knowledge workspace HTTP fixture for headless Chromium browser probes.

Replaces the Knowledge parts of the retired ``scripts/preview_knowledge.py`` and
``scripts/run_onboarding_aesthetic_preview.py``. It extends the Web Chat fixture
(``tests/web_chat_browser_fixture.py``), so sign-in, ``/webchat`` and the classic
``/webchat?view=knowledge`` page work unchanged, and adds only the routes the
standalone ``/knowledge`` workspace needs:

- ``/knowledge`` and ``/knowledge-assets/*`` served from the compiled bundle with
  the gateway's own header and asset-path helpers
  (``assistant_gateway.interactive_apps.website_support``);
- ``/api/web-chat/knowledge/*`` reads, changes, Wiki Health and ZIP exports
  answered from in-memory sample pages in the shapes the real gateway sends
  (``assistant_gateway.interactive_apps.website_handlers.knowledge``).

The fixture follows the gateway's rules that the probe and
``tests/test_gateway_knowledge_workspace.py`` check: every read except ``/access``
and every change needs a ``session_key`` (400 without one), changes need the
permission CSRF header (403 without it), page names are slugified, and export
failures answer with a structured refusal instead of dropping the connection.
Nothing is written to disk; a body with an ``@`` answers with a review flag until
it is saved anyway, to exercise that flow. Unknown routes fall through to the
Web Chat fixture, which records them on ``server.unhandled_requests``.
"""

from __future__ import annotations

import copy
from dataclasses import asdict
from datetime import datetime, timezone
from functools import partial
from http import HTTPStatus
import json
from pathlib import Path
import re
import threading
from typing import Any
from urllib import parse as urllib_parse

from assistant_gateway.application.ask_conversation_pages import build_ask_conversation_pages
from assistant_gateway.application.knowledge_health import (
    EXPORT_MAX_PAGES,
    HEALTH_MAX_PAGES,
    summarize_knowledge_health,
)
from assistant_gateway.application.transcript_service import summarize_knowledge_view
from assistant_gateway.interactive_apps.website_handlers.workspace_download import (
    build_content_disposition,
    download_security_headers,
)
from assistant_gateway.interactive_apps.website_support import (
    KNOWLEDGE_APP_ASSET_ROOT,
    KNOWLEDGE_ASSET_MAX_BYTES,
    KNOWLEDGE_ASSETS_PREFIX,
    KNOWLEDGE_WORKSPACE_ROUTE,
    knowledge_asset_headers,
    knowledge_shell_headers,
    parse_knowledge_asset_request,
)
from custom_messages.contracts.control_v1 import KnowledgePageDetailPayload
from custom_messages.contracts.knowledge_view_v1 import (
    KnowledgeView,
    decode_knowledge_view,
    encode_knowledge_view,
)
from knowledge_base.exporter import (
    ExportBundle,
    ExportFormat,
    ExportNote,
    ExportOptions,
    ExportPage,
    ExportSizeLimitError,
    ExportSpace,
    KnowledgeExportError,
    build_export_zip_bytes,
    format_editor_label,
)
from knowledge_base.text import slugify
from tests.web_chat_browser_fixture import (
    DEFAULT_ASSET_ROOT,
    OWNER,
    STREAM_HEARTBEAT_SECONDS,
    WEB_CHAT_PREVIEW_CSRF_TOKEN,
    WebChatFixtureHandler,
    WebChatFixtureServer,
)
from ua_kernel import safe_open
from ua_kernel.gateway_domain.sessions import SessionRecord
from ua_kernel.gateway_domain.transcript import (
    GatewayTranscriptMessage,
    TranscriptKnowledgeViewSummary,
)
from ua_kernel.knowledge.vocabulary import KnowledgeSpace, OPEN_NOTES_READ_LIMIT, PageStatus
from visual_language.ask_conversation import (
    ASK_CONVERSATION_TAG,
    is_saved_ask_conversation_body,
    resolve_ask_conversation_lenient,
)
from visual_language.design import DesignValidationError, strip_front_matter, validate_page_design

KNOWLEDGE_PREFIX = "/api/web-chat/knowledge"
ASK_THREAD_ROUTE = f"{KNOWLEDGE_PREFIX}/ask-thread"
ASK_THREAD_NEW_ROUTE = f"{ASK_THREAD_ROUTE}/new"
ASK_HISTORY_ROUTE = f"{KNOWLEDGE_PREFIX}/ask-history"
ASK_THREAD_ALIAS = "Ask · Knowledge · Preview User"

_HOME_BODY = """\
> [!NOTE] Editorial workspace
> Pages render locally with KaTeX math, sanitized Mermaid diagrams, syntax-highlighted code, and zero external requests.

## Shipping software

Start with [[release-process|Release process]] and [[ci-pipeline|CI pipeline]] before tagging a release, or draft [[rollback-plan]] for emergency recovery[^1].

### Delivery checklist

- [x] Run local unit and browser checks
- [ ] Publish updated release notes

## Reliability targets

API latency stays within $p_{99} \\le 120\\text{ ms}$, and service availability follows:

$$
\\text{SLO} = \\frac{\\text{good}}{\\text{total}}
$$

```mermaid
graph TD
  A[Draft page] --> B[Review changes]
  B --> C[Publish to team]
```

```python
def release_tag(major: int, minor: int, patch: int) -> str:
    return f"v{major}.{minor}.{patch}"
```

## Team roster

| Name | Role |
| --- | --- |
| Ann Smith | Lead engineer |
| Bob Jones | Designer |

## Operations

- [[on-call-handbook|On-call handbook]]

## Comprehensive cross-team incident coordination and post-release verification guidelines

Keep incident summaries concise and link relevant runbooks when handing off between shifts.

[^1]: Footnotes stay local and export cleanly to Markdown vaults and offline HTML.
"""

_RELEASE_PROCESS_REVISIONS: dict[int, str] = {
    1: (
        "## Steps\n\n1. Update `VERSION`.\n2. Tag `vX.Y.Z` and push the tag."
    ),
    2: (
        "## Steps\n\n1. Update `VERSION` and the changelog.\n"
        "2. Tag `vX.Y.Z` and push the tag.\n\nSee [[ci-pipeline]] for tag builds."
    ),
    3: (
        "## Steps\n\n1. Update `VERSION` and the changelog.\n2. Run the unit tests.\n"
        "3. Tag `vX.Y.Z` and push the tag.\n\nSee [[ci-pipeline]] for what runs on the tag."
    ),
    4: (
        "## Steps\n\n1. Update `VERSION` and the changelog.\n2. Run the full test suite.\n"
        "3. Tag `vX.Y.Z` and push the tag.\n\nSee [[ci-pipeline]] for what runs on the tag, "
        "[[old-release-checklist|the old checklist]] for history, and [[rollback-plan]] when a release fails."
    ),
}

_PAGES: dict[str, dict[str, Any]] = {
    "home": {
        "title": "Home",
        "page_type": "reference",
        "summary": "Start here to find the team's guides and references.",
        "tags": ["overview", "handbook"],
        "revision": 1,
        "body": _HOME_BODY,
        "updated_at_utc": "2026-10-11T09:00:00Z",
        "last_editor": {"kind": "person", "label": "You"},
    },
    "release-process": {
        "title": "Release process",
        "page_type": "how-to",
        "summary": "How we tag, test and publish a release.",
        "tags": ["release", "ci"],
        "revision": 4,
        "body": _RELEASE_PROCESS_REVISIONS[4],
        "updated_at_utc": "2026-10-10T15:42:00Z",
        "last_editor": {"kind": "person", "label": "You"},
    },
    "ci-pipeline": {
        "title": "CI pipeline",
        "page_type": "reference",
        "summary": "Which jobs run on pushes, pull requests and tags.",
        "tags": ["ci"],
        "revision": 2,
        "body": "Pushes run the fast suite. Tags also build the container and the docs.",
        "updated_at_utc": "2026-10-09T09:10:00Z",
        "last_editor": {
            "kind": "agent",
            "agent_type": "KnowledgeCuratorAgent",
            "label": "KnowledgeCuratorAgent",
        },
    },
    "on-call-handbook": {
        "title": "On-call handbook",
        "page_type": "how-to",
        "summary": "What to do when the pager goes off.",
        "tags": ["operations"],
        "revision": 7,
        "body": "Acknowledge within five minutes, then open an incident thread.",
        "updated_at_utc": "2026-10-08T21:00:00Z",
        "last_editor": {"kind": "person", "label": "Beatrix"},
        "frozen_until_utc": "2027-10-12T09:00:00Z",
    },
    "retired-runbook": {
        "title": "Retired runbook",
        "page_type": "how-to",
        "summary": "An archived page you can restore.",
        "tags": ["operations"],
        "revision": 2,
        "status": "archived",
        "body": "These instructions are retired. Restore this page to edit them again.",
        "updated_at_utc": "2026-10-07T10:00:00Z",
        "last_editor": {"kind": "person", "label": "You"},
    },
}
_PERSONAL: dict[str, dict[str, Any]] = {
    "travel-preferences": {
        "title": "Travel preferences",
        "page_type": "reference",
        "summary": "Seats, hotels and timing I like.",
        "tags": ["travel"],
        "revision": 1,
        "body": "Window seats, morning flights, hotels near the venue.",
        "updated_at_utc": "2026-10-07T08:00:00Z",
        "last_editor": {"kind": "person", "label": "You"},
    },
}
_PROPOSAL: dict[str, Any] = {
    "contribution_id": "kb_contrib_preview",
    "kind": "edit",
    "page": "release-process",
    "title": "Release process",
    "page_type": "how-to",
    "summary": "How we tag, test and publish a release.",
    "tags": ["release", "ci"],
    "body": (
        "## Steps\n\n1. Update `VERSION` and the changelog.\n2. Run the full test suite.\n"
        "3. Run the Chromium probes.\n4. Tag `vX.Y.Z` and push the tag.\n\nSee [[ci-pipeline]] for what runs on the tag."
    ),
    "change_summary": "The release review found the browser checks were skipped once.",
    "base_revision": 4,
    "agent_type": "WebResearchAgent",
    "created_at_utc": "2026-10-11T07:30:00Z",
    "review_flags": [],
}
# A merged page's name leads to the page it was merged into.
_REDIRECTS = {"old-release-checklist": "release-process"}
_LINK_RE = re.compile(r"\[\[([^\[\]|\n]{1,200})(?:\|[^\[\]\n]{0,200})?\]\]")
_EMAIL_FLAG = {
    "kind": "email_address",
    "label": "an email address",
    "field": "body",
    "line": 1,
    "column": 1,
}


def _new_page_proposal(
    name: str, title: str, body: str, flags: list[dict[str, Any]]
) -> dict[str, Any]:
    return {
        **_PROPOSAL,
        "contribution_id": f"kb_contrib_{name}",
        "kind": "create",
        "page": name,
        "title": title,
        "page_type": "reference",
        "summary": "",
        "tags": ["tools"],
        "body": body,
        "base_revision": 0,
        "change_summary": "New tool page for the tools index.",
        "agent_type": "TeamArchitect",
        "review_flags": flags,
    }


# New-page proposals beside the edit, so the My proposals toolbar (select, publish
# selected, publish all) has several rows to review; one carries a flag.
_NEW_PAGE_PROPOSALS = [
    _new_page_proposal(
        "tool-drag-and-drop",
        "Drag and drop",
        "A toolkit for sortable lists.\n\nBack to [[tools]].",
        [],
    ),
    _new_page_proposal(
        "tool-toasts",
        "Toasts",
        "Short notifications.\n\nMaintainer: maintainer@example.com",
        [_EMAIL_FLAG],
    ),
    _new_page_proposal(
        "tool-popovers",
        "Popovers",
        "Positioning for floating elements.\n\nBack to [[tools]].",
        [],
    ),
]


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _parse_bool(raw: str | None, *, default: bool) -> bool:
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


class KnowledgeFixtureState:
    """In-memory per-server fixture state for Knowledge pages, history, health, and exports."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.team: dict[str, dict[str, Any]] = copy.deepcopy(_PAGES)
        self.personal: dict[str, dict[str, Any]] = copy.deepcopy(_PERSONAL)
        self.redirects: dict[str, str] = dict(_REDIRECTS)
        self.proposals: list[dict[str, Any]] = [
            copy.deepcopy(_PROPOSAL),
            *(copy.deepcopy(proposal) for proposal in _NEW_PAGE_PROPOSALS),
        ]
        self.advance_approval: bool = False
        self.notes: dict[tuple[str, str], list[dict[str, Any]]] = {
            ("team", "release-process"): [
                {
                    "note_id": "kb_note_preview",
                    "body": "Mention the docs build on tags.",
                    "created_at_utc": "2026-10-10T16:00:00Z",
                    "editor": {
                        "kind": "agent",
                        "agent_type": "KnowledgeCuratorAgent",
                        "label": "KnowledgeCuratorAgent",
                    },
                }
            ]
        }
        self.revisions: dict[tuple[str, str], dict[int, str]] = {
            ("team", "release-process"): dict(_RELEASE_PROCESS_REVISIONS),
            ("team", "ci-pipeline"): {
                1: "Pushes run the fast suite.",
                2: _PAGES["ci-pipeline"]["body"],
            },
        }
        for space_name, store in (("team", self.team), ("personal", self.personal)):
            for slug, page in store.items():
                rev_map = self.revisions.setdefault((space_name, slug), {})
                rev_map.setdefault(int(page["revision"]), page["body"])

    def _space_store(self, space: str) -> dict[str, dict[str, Any]]:
        return self.team if space == "team" else self.personal

    def _summary(self, space: str, name: str, page: dict[str, Any]) -> dict[str, Any]:
        return {
            "space": space,
            "page": name,
            "title": page["title"],
            "page_type": page.get("page_type", "reference"),
            "summary": page.get("summary", ""),
            "tags": list(page.get("tags") or []),
            "revision": int(page["revision"]),
            "status": page.get("status", "active"),
            "updated_at_utc": page["updated_at_utc"],
            "snippet": "",
        }

    def _links(self, space: str, body: str) -> list[dict[str, Any]]:
        links = []
        for raw in dict.fromkeys(match.strip() for match in _LINK_RE.findall(body)):
            target_space = space
            name = raw
            if "/" in raw:
                prefix, rest = raw.split("/", 1)
                if prefix in {"team", "personal"} and rest:
                    target_space, name = prefix, rest
            target_store = self._space_store(target_space)
            exists = name in target_store or (target_space == "team" and name in self.redirects)
            links.append(
                {
                    "written": raw,
                    "space": target_space,
                    "page": name,
                    "exists": exists,
                }
            )
        return links

    def _detail(
        self, space: str, name: str, *, revision: int | None = None
    ) -> dict[str, Any] | None:
        redirected_from = ""
        if space == "team" and name in self.redirects:
            redirected_from, name = f"team/{name}", self.redirects[name]
        store = self._space_store(space)
        page = store.get(name)
        if page is None:
            return None
        current_rev = int(page["revision"])
        shown_revision = 0
        body = page["body"]
        if revision is not None and revision != current_rev:
            rev_map = self.revisions.get((space, name), {})
            if revision in rev_map:
                body = rev_map[revision]
                shown_revision = revision
            elif 1 <= revision <= current_rev:
                shown_revision = revision
        backlinks = [
            self._summary(space, other, data)
            for other, data in store.items()
            if other != name
            and data.get("status", "active") == "active"
            and (
                f"[[{name}]]" in data["body"]
                or f"[[{name}|" in data["body"]
                or f"[[{space}/{name}]]" in data["body"]
                or f"[[{space}/{name}|" in data["body"]
            )
        ]
        notes = list(self.notes.get((space, name), []))
        pending_count = sum(
            1 for prop in self.proposals if space == "team" and prop["page"] == name
        )
        return {
            **self._summary(space, name, page),
            "body": body,
            "display_body": strip_front_matter(body),
            "created_at_utc": page.get("created_at_utc", "2026-09-30T10:00:00Z"),
            "frozen_until_utc": page.get("frozen_until_utc", ""),
            "shown_revision": shown_revision,
            "last_editor": page["last_editor"],
            "backlinks": backlinks,
            "open_notes": notes,
            "pending_contributions": pending_count,
            "links": self._links(space, body),
            "redirected_from": redirected_from,
        }

    def _list(self, query: dict[str, list[str]]) -> dict[str, Any]:
        space = (query.get("space") or ["team"])[0]
        status = (query.get("status") or ["active"])[0]
        words = [word for word in (query.get("query") or [""])[0].lower().split() if word]
        pages = self._space_store(space)
        found = [
            self._summary(space, name, page)
            for name, page in pages.items()
            if page.get("status", "active") == status
            and all(
                word in (name + " " + page["title"] + " " + page.get("summary", "") + " " + page["body"]).lower()
                for word in words
            )
        ]
        if words:
            found.sort(
                key=lambda item: (
                    0
                    if all(
                        word in (item["page"] + " " + item["title"]).lower()
                        for word in words
                    )
                    else 1
                )
            )
        offset = max(0, int((query.get("offset") or ["0"])[0]))
        return {
            "status": "ok",
            "action": "list",
            "pages": found[offset : offset + 20],
            "total": len(found),
        }

    def _history(self, space: str, name: str) -> dict[str, Any] | None:
        detail = self._detail(space, name)
        if detail is None:
            return None
        editors = [
            {"kind": "person", "label": "You"},
            {
                "kind": "agent",
                "agent_type": "KnowledgeCuratorAgent",
                "label": "KnowledgeCuratorAgent",
            },
            {"kind": "person", "label": "Beatrix"},
            {"kind": "person", "label": "You"},
        ]
        revisions = [
            {
                "revision": detail["revision"] - index,
                "title": detail["title"],
                "status": "active",
                "change_kind": "create" if detail["revision"] - index == 1 else "edit",
                "change_summary": "Edit published after review" if index == 1 else "",
                "created_at_utc": detail["updated_at_utc"]
                if index == 0
                else f"2026-10-{max(1, 10 - index):02d}T12:00:00Z",
                "editor": editors[index % 4],
            }
            for index in range(detail["revision"])
        ]
        return {
            "status": "ok",
            "action": "history",
            "pages": [detail],
            "revisions": revisions,
            "total": detail["revision"],
        }

    def _health(self, query: dict[str, list[str]]) -> dict[str, Any]:
        raw_space = ((query.get("space") or ["team"])[0] or "team").strip().lower()
        try:
            export_space = ExportSpace(raw_space)
        except ValueError:
            export_space = ExportSpace.TEAM
        spaces = (
            ("team", "personal")
            if export_space is ExportSpace.ALL
            else (export_space.value,)
        )
        details: list[KnowledgePageDetailPayload] = []
        for space_name in spaces:
            for slug, page in self._space_store(space_name).items():
                if page.get("status", "active") != "active":
                    continue
                raw = self._detail(space_name, slug)
                if raw is not None:
                    details.append(KnowledgePageDetailPayload.model_validate(raw))
        return summarize_knowledge_health(
            details,
            space=export_space,
            now=datetime.now(timezone.utc),
            total_pages=len(details),
            page_limit=HEALTH_MAX_PAGES,
            truncated=False,
            failed_reads=0,
        )

    def _to_export_page(
        self, space_name: str, slug: str, status_str: str, *, include_notes: bool
    ) -> ExportPage | None:
        detail = self._detail(space_name, slug)
        if detail is None:
            return None
        notes = (
            tuple(
                ExportNote(
                    note_id=str(note.get("note_id") or ""),
                    body=str(note.get("body") or ""),
                    status="open",
                    author=format_editor_label(
                        kind=str((note.get("editor") or {}).get("kind") or "person"),
                        agent_type=str((note.get("editor") or {}).get("agent_type") or ""),
                    ),
                    created_at_utc=str(note.get("created_at_utc") or ""),
                )
                for note in detail["open_notes"]
            )
            if include_notes
            else ()
        )
        editor = detail.get("last_editor") or {}
        return ExportPage(
            space=KnowledgeSpace(space_name),
            slug=slug,
            title=str(detail["title"]),
            page_type=str(detail.get("page_type") or "reference"),
            summary=str(detail.get("summary") or ""),
            tags=tuple(str(tag) for tag in detail.get("tags") or ()),
            body=str(detail["body"]),
            status=PageStatus(status_str),
            revision=int(detail["revision"]),
            created_at_utc=str(detail["created_at_utc"]),
            updated_at_utc=str(detail["updated_at_utc"]),
            updated_by=format_editor_label(
                kind=str(editor.get("kind") or "person"),
                agent_type=str(editor.get("agent_type") or ""),
            ),
            notes=notes,
            revisions=(),
        )

    def _collect_export_pages(
        self, space: ExportSpace, *, include_archived: bool, include_notes: bool
    ) -> list[ExportPage]:
        spaces = ("team", "personal") if space is ExportSpace.ALL else (space.value,)
        pages: list[ExportPage] = []
        for space_name in spaces:
            for slug, page in sorted(self._space_store(space_name).items()):
                status_str = str(page.get("status", "active"))
                if status_str == "archived" and not include_archived:
                    continue
                exported = self._to_export_page(
                    space_name, slug, status_str, include_notes=include_notes
                )
                if exported is not None:
                    pages.append(exported)
        return pages

    def build_export(
        self, query: dict[str, list[str]]
    ) -> tuple[bytes, dict[str, str]]:
        raw_format = ((query.get("format") or ["markdown"])[0] or "markdown").strip().lower()
        raw_space = ((query.get("space") or ["team"])[0] or "team").strip().lower()
        fmt = ExportFormat(raw_format) if raw_format in {"markdown", "html"} else ExportFormat.MARKDOWN
        space = ExportSpace(raw_space) if raw_space in {"team", "personal", "all"} else ExportSpace.TEAM
        include_archived = _parse_bool((query.get("include_archived") or [""])[0], default=False)
        include_notes = _parse_bool((query.get("include_notes") or [""])[0], default=True)

        with self._lock:
            export_pages = self._collect_export_pages(
                space, include_archived=include_archived, include_notes=include_notes
            )
            redirects = {
                (KnowledgeSpace.TEAM, old_slug): (KnowledgeSpace.TEAM, target_slug)
                for old_slug, target_slug in self.redirects.items()
                if space in {ExportSpace.TEAM, ExportSpace.ALL}
            }
            bundle = ExportBundle(
                team_id="preview-team",
                space=space,
                exported_at_utc=_utc_now_iso(),
                pages=tuple(export_pages),
                redirects=redirects,
                include_archived=include_archived,
                include_notes=include_notes,
                include_history=False,
                truncated=False,
                incomplete=False,
                notes_per_page_limit=OPEN_NOTES_READ_LIMIT if include_notes else None,
                page_limit=EXPORT_MAX_PAGES,
                total_available_pages=len(export_pages),
            )
            options = ExportOptions(
                format=fmt,
                space=space,
                include_archived=include_archived,
                include_notes=include_notes,
                include_history=False,
            )
            zip_bytes = build_export_zip_bytes(bundle, options)

        filename = f"knowledge-{space.value}-{fmt.value}.zip"
        headers = {
            **download_security_headers(),
            "Content-Disposition": build_content_disposition(
                filename, disposition="attachment"
            ),
            "X-Knowledge-Export-Scope": space.value,
            "X-Knowledge-Export-Format": fmt.value,
            "X-Knowledge-Export-Page-Count": str(len(export_pages)),
            "X-Knowledge-Export-Truncated": "false",
            "X-Knowledge-Export-Incomplete": "false",
            "X-Knowledge-Export-Page-Limit": str(EXPORT_MAX_PAGES),
            "X-Knowledge-Export-Total-Available": str(len(export_pages)),
            "X-Knowledge-Export-Failed-Reads": "0",
        }
        return zip_bytes, headers

    def _contribution(self, proposal: dict[str, Any], full: bool) -> dict[str, Any]:
        if not full:
            return {**proposal, "body": "", "display_body": "", "current": None}
        current = self._detail("team", proposal["page"]) if proposal["kind"] != "create" else None
        return {**proposal, "display_body": strip_front_matter(str(proposal.get("body") or "")), "current": current}

    def _proposal_answer(self, rest: list[str]) -> dict[str, Any] | None:
        if not rest:
            rows = [self._contribution(proposal, False) for proposal in self.proposals]
            return {
                "status": "ok",
                "action": "list_contributions",
                "contributions": rows,
                "total": len(rows),
            }
        chosen = next(
            (proposal for proposal in self.proposals if [proposal["contribution_id"]] == rest),
            None,
        )
        return (
            {
                "status": "ok",
                "action": "read_contribution",
                "contribution": self._contribution(chosen, True),
            }
            if chosen
            else None
        )

    def answer_get(
        self, route: str, query: dict[str, list[str]]
    ) -> dict[str, Any] | None:
        parts = route.removeprefix(KNOWLEDGE_PREFIX).strip("/").split("/")
        with self._lock:
            if parts == ["access"]:
                return {"status": "ok", "enabled": True}
            if parts == ["pages"]:
                return self._list(query)
            if parts[:1] == ["pages"] and len(parts) == 3:
                raw_rev = (query.get("revision") or [""])[0].strip()
                rev_num = int(raw_rev) if raw_rev.isdigit() else None
                detail = self._detail(parts[1], parts[2], revision=rev_num)
                return {"status": "ok", "action": "read", "page": detail} if detail else None
            if parts[:1] == ["pages"] and len(parts) == 4 and parts[3] == "history":
                return self._history(parts[1], parts[2])
            if parts == ["counts"]:
                return {"status": "ok", "pending_proposals": len(self.proposals)}
            if parts == ["advance-approval"]:
                return {"status": "ok", "advance_approval": _approval(self.advance_approval)}
            if parts[:1] == ["contributions"]:
                return self._proposal_answer(parts[1:])
            if parts == ["health"]:
                return self._health(query)
            return None

    def _decide_contribution(
        self, contrib_id: str, decision: str, body: dict[str, Any]
    ) -> tuple[HTTPStatus, dict[str, Any]]:
        chosen = next(
            (p for p in self.proposals if p["contribution_id"] == contrib_id),
            None,
        )
        if chosen is not None:
            self.proposals = [p for p in self.proposals if p["contribution_id"] != contrib_id]
            if decision == "publish":
                slug = slugify(str(body.get("page") or chosen["page"])) or chosen["page"]
                existing = self.team.get(slug)
                next_rev = int(existing["revision"]) + 1 if existing else 1
                new_body = str(body.get("body") or chosen["body"])
                self.team[slug] = {
                    "title": str(body.get("title") or chosen["title"]),
                    "page_type": str(chosen.get("page_type") or "reference"),
                    "summary": str(body.get("summary") or chosen.get("summary") or ""),
                    "tags": list(body.get("tags") or chosen.get("tags") or []),
                    "revision": next_rev,
                    "status": "active",
                    "body": new_body,
                    "updated_at_utc": _utc_now_iso(),
                    "last_editor": {"kind": "person", "label": "You"},
                }
                self.revisions.setdefault(("team", slug), {})[next_rev] = new_body
                return HTTPStatus.OK, {"status": "ok", "page": self._detail("team", slug)}
        return HTTPStatus.OK, {"status": "ok", "page": self._detail("team", _PROPOSAL["page"])}

    def _create_page(
        self, space: str, body: dict[str, Any]
    ) -> tuple[HTTPStatus, dict[str, Any]]:
        store = self._space_store(space)
        title = str(body.get("title") or "").strip() or "Untitled"
        slug = slugify(str(body.get("page") or "")) or slugify(title) or "untitled"
        if slug in store and store[slug].get("status", "active") == "active":
            return HTTPStatus.CONFLICT, {
                "status": "refused",
                "error": {
                    "code": "already_exists",
                    "message": f"A page named '{slug}' already exists.",
                },
            }
        new_body = str(body.get("body") or "")
        try:
            validate_page_design(new_body)
        except DesignValidationError as exc:
            return HTTPStatus.BAD_REQUEST, {
                "status": "refused",
                "error": {"code": "invalid", "message": str(exc)},
            }
        now_iso = _utc_now_iso()
        store[slug] = {
            "title": title,
            "page_type": str(body.get("page_type") or "reference"),
            "summary": str(body.get("summary") or ""),
            "tags": list(body.get("tags") or []),
            "revision": 1,
            "status": "active",
            "body": new_body,
            "created_at_utc": now_iso,
            "updated_at_utc": now_iso,
            "last_editor": {"kind": "person", "label": "You"},
        }
        self.revisions[(space, slug)] = {1: new_body}
        return HTTPStatus.OK, {
            "status": "ok",
            "page": self._detail(space, slug),
            "review_flags": [],
        }

    def _apply_page_action(
        self, space: str, slug: str, action: str, body: dict[str, Any]
    ) -> tuple[HTTPStatus, dict[str, Any]] | None:
        existing = self._space_store(space).get(slug)
        if existing is None:
            return HTTPStatus.NOT_FOUND, {
                "status": "refused",
                "error": {"code": "not_found", "message": "There is no such page in the preview."},
            }
        if action == "save":
            new_body = str(body.get("body") if body.get("body") is not None else existing["body"])
            is_saved_ask = is_saved_ask_conversation_body(str(existing.get("body") or ""))
            if is_saved_ask:
                same_content = (
                    existing.get("status") == "archived"
                    and str(body.get("title") or existing["title"]) == existing["title"]
                    and str(body.get("summary") if body.get("summary") is not None else existing.get("summary", ""))
                    == str(existing.get("summary", ""))
                    and (
                        not isinstance(body.get("tags"), list)
                        or [str(t) for t in body["tags"]] == list(existing.get("tags") or [])
                    )
                    and new_body == str(existing.get("body") or "")
                )
                if not same_content:
                    return HTTPStatus.FORBIDDEN, {
                        "status": "refused",
                        "error": {
                            "code": "not_allowed",
                            "message": "Saved Ask conversations are read-only and cannot be edited.",
                        },
                    }
            elif is_saved_ask_conversation_body(new_body):
                return HTTPStatus.FORBIDDEN, {
                    "status": "refused",
                    "error": {
                        "code": "not_allowed",
                        "message": "Saved Ask conversation metadata can only be created by New conversation.",
                    },
                }
            try:
                validate_page_design(new_body)
            except DesignValidationError as exc:
                return HTTPStatus.BAD_REQUEST, {
                    "status": "refused",
                    "error": {"code": "invalid", "message": str(exc)},
                }
            next_rev = int(existing["revision"]) + 1
            existing["title"] = str(body.get("title") or existing["title"])
            if body.get("summary") is not None:
                existing["summary"] = str(body["summary"])
            if isinstance(body.get("tags"), list):
                existing["tags"] = [str(tag) for tag in body["tags"]]
            existing["body"] = new_body
            existing["revision"] = next_rev
            existing["status"] = "active"
            existing["updated_at_utc"] = _utc_now_iso()
            existing["last_editor"] = {"kind": "person", "label": "You"}
            self.revisions.setdefault((space, slug), {})[next_rev] = new_body
        elif action in {"archive", "restore"}:
            existing["status"] = "archived" if action == "archive" else "active"
            existing["updated_at_utc"] = _utc_now_iso()
        elif action == "revert":
            if is_saved_ask_conversation_body(str(existing.get("body") or "")):
                return HTTPStatus.FORBIDDEN, {
                    "status": "refused",
                    "error": {
                        "code": "not_allowed",
                        "message": "Saved Ask conversations are read-only and cannot be reverted.",
                    },
                }
            target_rev = int(body.get("revision") or 1)
            rev_body = self.revisions.get((space, slug), {}).get(target_rev, existing["body"])
            next_rev = int(existing["revision"]) + 1
            existing["body"] = rev_body
            existing["revision"] = next_rev
            existing["status"] = "active"
            existing["updated_at_utc"] = _utc_now_iso()
            self.revisions.setdefault((space, slug), {})[next_rev] = rev_body
        elif action == "notes":
            if is_saved_ask_conversation_body(str(existing.get("body") or "")):
                return HTTPStatus.FORBIDDEN, {
                    "status": "refused",
                    "error": {
                        "code": "not_allowed",
                        "message": "Saved Ask conversations are read-only and cannot have notes added.",
                    },
                }
            note_body = str(body.get("note") or body.get("body") or "").strip()
            if note_body:
                note_list = self.notes.setdefault((space, slug), [])
                note_list.append(
                    {
                        "note_id": f"kb_note_preview_{len(note_list) + 1}",
                        "body": note_body,
                        "created_at_utc": _utc_now_iso(),
                        "editor": {"kind": "person", "label": "You"},
                    }
                )
        else:
            return None
        return HTTPStatus.OK, {
            "status": "ok",
            "page": self._detail(space, slug),
            "review_flags": [],
        }

    def can_read_page_revision(self, page_ref: str, revision: int) -> tuple[bool, dict[str, Any] | None]:
        """Return whether ``team/<slug>`` or ``personal/<slug>`` at ``revision`` exists."""
        if "/" not in page_ref:
            return False, None
        space, slug = page_ref.split("/", 1)
        if space not in {"team", "personal"} or not slug:
            return False, None
        with self._lock:
            store = self._space_store(space)
            page = store.get(slug)
            if page is None:
                return False, None
            current_rev = int(page["revision"])
            if revision < 1 or revision > current_rev:
                return False, None
            detail = self._detail(space, slug, revision=revision)
            return detail is not None, detail

    def add_ask_proposal(self, *, space: str, page_slug: str, section_heading: str) -> dict[str, Any] | None:
        """Create a new pending team-page contribution during an Ask conversation."""
        if space != "team":
            return None
        with self._lock:
            existing = self.team.get(page_slug)
            if existing is None:
                return None
            seq = len(self.proposals) + 1
            contrib_id = f"kb_contrib_ask_{page_slug}_{seq}"
            proposal = {
                "contribution_id": contrib_id,
                "kind": "edit",
                "page": page_slug,
                "title": existing["title"],
                "page_type": existing.get("page_type", "reference"),
                "summary": existing.get("summary", ""),
                "tags": list(existing.get("tags") or []),
                "body": existing["body"]
                + f"\n\n> [!NOTE] Suggested update ({section_heading or 'Overview'})\n> Clarified the step from Ask.\n",
                "change_summary": (
                    f"Clarified {section_heading} based on your Ask question."
                    if section_heading
                    else "Clarified this page based on your Ask question."
                ),
                "base_revision": int(existing["revision"]),
                "agent_type": "TeamArchitect",
                "created_at_utc": _utc_now_iso(),
                "review_flags": [],
            }
            self.proposals.insert(0, proposal)
            return copy.deepcopy(proposal)

    def save_ask_pages(self, built_pages: list[Any]) -> None:
        """Persist built saved Ask conversation pages into the preview personal space."""
        now_iso = _utc_now_iso()
        with self._lock:
            for part in built_pages:
                slug = str(part.slug)
                if slug in self.personal:
                    continue
                self.personal[slug] = {
                    "title": str(part.title),
                    "page_type": "reference",
                    "summary": str(part.summary or ""),
                    "tags": list(part.tags),
                    "revision": 1,
                    "status": "active",
                    "body": str(part.body),
                    "created_at_utc": now_iso,
                    "updated_at_utc": now_iso,
                    "last_editor": {"kind": "person", "label": "You"},
                }
                self.revisions[("personal", slug)] = {1: str(part.body)}

    def list_ask_history(self) -> dict[str, Any]:
        """Return newest 25 active saved Ask conversation pages in personal space."""
        with self._lock:
            items: list[dict[str, Any]] = []
            for slug, page in self.personal.items():
                if page.get("status", "active") != "active":
                    continue
                tags = list(page.get("tags") or [])
                if ASK_CONVERSATION_TAG not in tags:
                    continue
                meta = resolve_ask_conversation_lenient(str(page.get("body") or ""))
                items.append(
                    {
                        "space": "personal",
                        "page": slug,
                        "page_ref": f"personal/{slug}",
                        "url": f"/knowledge?space=personal&page={urllib_parse.quote(slug, safe='')}",
                        "title": str(page.get("title") or slug),
                        "started_at": meta.started_at if meta else None,
                        "ended_at": meta.ended_at if meta else None,
                        "updated_at_utc": str(page.get("updated_at_utc") or ""),
                        "message_count": meta.message_count if meta else None,
                        "part": meta.part if meta else None,
                        "part_count": meta.part_count if meta else None,
                        "last_page_title": meta.last_page.title if (meta and meta.last_page) else None,
                    }
                )
            items.sort(
                key=lambda row: str(row.get("ended_at") or row.get("updated_at_utc") or ""),
                reverse=True,
            )
            return {
                "status": "ok",
                "items": items[:25],
                "total": len(items),
            }

    def answer_post(
        self, route: str, body: dict[str, Any]
    ) -> tuple[HTTPStatus, dict[str, Any]] | None:
        parts = route.removeprefix(KNOWLEDGE_PREFIX).strip("/").split("/")
        with self._lock:
            if parts == ["advance-approval"]:
                self.advance_approval = body.get("on") is True
                message = (
                    "Agents working for you now publish team pages without asking."
                    if self.advance_approval
                    else "Agents propose again."
                )
                return HTTPStatus.OK, {
                    "status": "ok",
                    "advance_approval": _approval(self.advance_approval),
                    "message": message,
                }
            if parts[:1] == ["contributions"] and len(parts) == 3:
                return self._decide_contribution(parts[1], parts[2], body)
            if parts[:1] != ["pages"] or len(parts) not in (2, 4):
                return None
            text = str(body.get("body") or body.get("note") or "")
            if "@" in text and body.get("confirm_review") is not True:
                return HTTPStatus.CONFLICT, {
                    "status": "refused",
                    "error": {
                        "code": "review_required",
                        "message": "This team page change contains email addresses. Everyone on the team will see it. "
                        "Confirm to save it anyway, or remove those details.",
                    },
                    "review_flags": [_EMAIL_FLAG],
                }
            space = parts[1]
            if space not in {"team", "personal"}:
                return HTTPStatus.BAD_REQUEST, {
                    "status": "refused",
                    "error": {"code": "invalid_request", "message": "Unknown knowledge space."},
                }
            if len(parts) == 2:
                return self._create_page(space, body)
            return self._apply_page_action(space, parts[2], parts[3], body)


def _approval(on: bool) -> dict[str, Any]:
    """The Publishing without asking switch (assistant_gateway.knowledge_advance_approval)."""

    return {
        "available": True,
        "on": on,
        "yours": on,
        "notice": "",
        "description": "Pages agents write for you go straight onto the team's pages instead of waiting here. "
        "Changes with private details still wait for you.",
    }


_ASK_WIRE_FIXTURE_PATH = Path(__file__).resolve().parent / "fixtures" / "knowledge_ask_wire.json"
_ASK_WIRE_FIXTURE = json.loads(_ASK_WIRE_FIXTURE_PATH.read_text(encoding="utf-8"))
_ASK_STORED_REPLY_TEMPLATE = str(_ASK_WIRE_FIXTURE["stored_reply_with_citation"]["content"])


def _knowledge_citation_href(space: str, slug: str, section_slug: str) -> str:
    return (
        f"/knowledge?space={urllib_parse.quote(space, safe='')}"
        f"&page={urllib_parse.quote(slug, safe='')}"
        f"#{urllib_parse.quote(section_slug, safe='')}"
    )


def _build_ask_reply_text(
    message: str,
    view: KnowledgeView | None,
    *,
    created_proposal: dict[str, Any] | None,
) -> str:
    """Build a realistic TeamLead Ask reply using the shared wire fixture's page-qualified citation format."""
    if "[simulate-long-links]" in message:
        return (
            "Reference URL: https://example.internal/knowledge/very/deep/path/segment/"
            "alpha-beta-gamma-delta-epsilon-zeta-eta-theta-iota-kappa-lambda-mu-nu-xi-omicron-"
            "pi-rho-sigma-tau-upsilon-phi-chi-psi-omega?query=extremelylongunbrokenquerystring1234567890\n\n"
            "Source links:\n"
            "- [https://example.internal/docs/operations/reliability-targets-and-incident-escalation-guide/revision-2026-12-19/full-checklist](https://example.internal/docs/operations/reliability-targets-and-incident-escalation-guide/revision-2026-12-19/full-checklist)\n"
            "- [https://example.internal/docs/architecture/protocol-one-dot-four-knowledge-view-envelope-specification/section-overflow](https://example.internal/docs/architecture/protocol-one-dot-four-knowledge-view-envelope-specification/section-overflow)\n"
            "- [https://example.internal/docs/runbooks/post-release-verification-and-rollback-verification-matrix/appendix](https://example.internal/docs/runbooks/post-release-verification-and-rollback-verification-matrix/appendix)\n\n"
            "```bash\n"
            "python3 scripts/verify_release_bundle.py --workspace /srv/universal-agents/production/knowledge --check-manifest --check-contrast --verbose-output --timeout-seconds 300\n"
            "```\n\n"
            "$$\\text{TotalLatency}_{p99} = \\sum_{i=0}^{24} (\\text{queue}_i + \\text{parse}_i + \\text{render}_i + \\text{verify}_i + \\text{publish}_i)$$\n\n"
            "Ordinary inline math: $x^{2^n}_{i_j}$, $\\sqrt{\\frac{a}{b}}$, $\\sum_{i=0}^{24} x_i$, $\\frac{1}{99.99}$, and $\\left(\\frac{\\frac{a}{b}}{c}\\right)$ stay inline without scrollbars.\n\n"
            "Inline formula check: $\\text{slo\\_budget\\_alpha\\_beta\\_gamma\\_delta\\_epsilon\\_zeta\\_eta\\_theta\\_iota\\_kappa\\_lambda\\_mu} = \\frac{1}{99.99}$ in prose.\n\n"
            "| Setting key | Default behavior | Scope | Documentation link |\n"
            "| --- | --- | --- | --- |\n"
            "| `agent.allowed_topologies_setting_name` | Hub and spoke default | Team services | [Topology guide](https://example.internal/docs/topologies/reference) |\n"
            "| `transport.credentials_rotation_grace_window_seconds` | Overlap rotation window | Transport | [Transport reference](https://example.internal/docs/transport/credentials) |\n"
            "| `knowledge.ask_window_scroll_overflow_policy` | Per-box code and table scroll | Workspace UI | [Workspace design](https://example.internal/docs/workspace/ask-window) |\n\n"
            "```ua-comparison\n"
            "caption: Ask window overflow matrix\n"
            "columns:\n"
            "  - Standard mode\n"
            "  - Dark mode\n"
            "  - High contrast mode\n"
            "rows:\n"
            "  - label: Scrollbar styling\n"
            "    values:\n"
            "      - Thin border token\n"
            "      - Dark color-scheme\n"
            "      - High-contrast border\n"
            "```\n"
        )
    if view is None:
        return f'Received your question: "{message}". Share your view if you want me to cite a specific section.'
    space, slug = view.page.split("/", 1)
    sec_label = view.section_heading or "Overview"
    sec_slug = view.section_slug or "overview"
    section_href = _knowledge_citation_href(space, slug, sec_slug)
    if (space, slug) == ("team", "release-process"):
        other_label, other_space, other_slug, other_sec = (
            "On-call handbook",
            "team",
            "on-call-handbook",
            "overview",
        )
    else:
        other_label, other_space, other_slug, other_sec = (
            "Release process",
            "team",
            "release-process",
            "steps",
        )
    other_href = _knowledge_citation_href(other_space, other_slug, other_sec)
    excerpt = (
        view.selection.text[:140]
        if view.selection is not None
        else (view.blocks_in_view[0].label if view.blocks_in_view else sec_label)
    )
    # Reuse the tracked wire fixture's stored_reply_with_citation phrasing so the browser
    # probe exercises the exact page-qualified link format TeamLead is told to send (C14, C50).
    base_reply = (
        _ASK_STORED_REPLY_TEMPLATE.replace(
            "[Rollback steps](/knowledge?space=team&page=release-process#rollback-steps)",
            f"[{sec_label}]({section_href})",
        )
        .replace("Run the rollback playbook before reopening writes.", excerpt)
        .replace(
            "[Escalation](/knowledge?space=team&page=oncall-guide#escalation)",
            f"[{other_label}]({other_href})",
        )
    )
    parts = [base_reply]
    if view.selection is not None:
        parts.append(
            f"Confirmed `{view.page}` (r{view.revision}, {view.selection.char_count} selected chars)."
        )
    if created_proposal is not None:
        parts.append(
            f"I prepared a pending edit proposal (`{created_proposal['contribution_id']}`) "
            f"for [{sec_label}]({section_href}) so you can review and publish it."
        )
    else:
        parts.append("Ask me to suggest an edit if you want a pending proposal.")
    return "\n\n".join(parts)


# Header names the Web Chat fixture's ``end_headers`` already sends.
_FIXTURE_OWNED_HEADERS = frozenset({"cache-control"})


class KnowledgeFixtureServer(WebChatFixtureServer):
    """Web Chat fixture server that also holds the Knowledge bundle folder and sample state."""

    def __init__(
        self,
        server_address: tuple[str, int],
        handler_class: type[KnowledgeFixtureHandler],
        *,
        knowledge_bundle_dir: Path,
    ) -> None:
        self.knowledge_bundle_dir = knowledge_bundle_dir
        self.knowledge_state = KnowledgeFixtureState()
        self.ask_lock = threading.Lock()
        self.ask_session: dict[str, Any] | None = None
        self.saved_ask_sessions: dict[str, dict[str, str]] = {}
        self.ask_live_progress: dict[str, dict[str, Any]] = {}
        self.ask_active_turns: dict[str, threading.Event] = {}
        self.recorded_ask_requests: list[dict[str, Any]] = []
        self._stream_cond = threading.Condition()
        self._shutting_down = False
        self._pending_timers: list[threading.Timer] = []
        super().__init__(server_address, handler_class)

    def notify_stream_event(self) -> None:
        with self._stream_cond:
            self._stream_cond.notify_all()

    def shutdown(self) -> None:
        with self._stream_cond:
            self._shutting_down = True
            self._stream_cond.notify_all()
        with self.ask_lock:
            timers = list(self._pending_timers)
            self._pending_timers.clear()
            active_events = list(self.ask_active_turns.values())
            self.ask_active_turns.clear()
        for ev in active_events:
            ev.set()
        for timer in timers:
            timer.cancel()
        super().shutdown()


class KnowledgeFixtureHandler(WebChatFixtureHandler):
    """Adds the ``/knowledge`` workspace and Ask routes to the Web Chat fixture handler."""

    server: KnowledgeFixtureServer  # type: ignore[assignment]

    def do_GET(self) -> None:  # noqa: N802
        route = urllib_parse.urlparse(self.path).path
        if route in {KNOWLEDGE_WORKSPACE_ROUTE, KNOWLEDGE_WORKSPACE_ROUTE + "/"}:
            self._serve_workspace_shell()
            return
        if route.startswith(KNOWLEDGE_ASSETS_PREFIX + "/"):
            self._serve_workspace_asset(route)
            return
        if route == ASK_THREAD_ROUTE:
            self._handle_get_ask_thread()
            return
        if route == ASK_HISTORY_ROUTE:
            self._handle_ask_history()
            return
        if route.startswith("/api/web-chat/sessions/") and route.endswith("/messages"):
            key = urllib_parse.unquote(
                route.removeprefix("/api/web-chat/sessions/").removesuffix("/messages")
            )
            with self.server.ask_lock:
                ask_key = self.server.ask_session["session_key"] if self.server.ask_session else ""
                saved_info = self.server.saved_ask_sessions.get(key)
                if (ask_key and key == ask_key) or saved_info is not None:
                    ask_msgs = [
                        m for m in self.server.web_chat_preview_messages if m.get("session_key") == key
                    ]
                else:
                    ask_msgs = None
            if ask_msgs is not None:
                if self._require_session():
                    limit_raw = self._query_value("limit", "50")
                    limit = int(limit_raw) if limit_raw.isdigit() else 50
                    payload: dict[str, Any] = {
                        "status": "ok",
                        "messages": ask_msgs[-max(1, limit) :],
                        "before_cursor": None,
                        "has_more": len(ask_msgs) > limit,
                        "event_cursor": self._event_cursor(),
                    }
                    if saved_info is not None:
                        payload["saved_knowledge_page"] = saved_info["saved_knowledge_page"]
                        payload["saved_knowledge_url"] = saved_info["saved_knowledge_url"]
                    self._write_json(payload)
                return
        if route == KNOWLEDGE_PREFIX + "/export":
            self._write_knowledge_export()
            return
        if route.startswith(KNOWLEDGE_PREFIX + "/"):
            self._write_knowledge_read(route)
            return
        super().do_GET()

    def do_POST(self) -> None:  # noqa: N802
        route = urllib_parse.urlparse(self.path).path
        if route == ASK_THREAD_ROUTE:
            self._handle_ensure_ask_thread()
            return
        if route == ASK_THREAD_NEW_ROUTE:
            self._handle_new_ask_conversation()
            return
        if route == "/api/web-chat/chat":
            self._handle_knowledge_chat()
            return
        if route.startswith(KNOWLEDGE_PREFIX + "/"):
            self._write_knowledge_change(route)
            return
        super().do_POST()

    def _write_event_stream(self) -> None:
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        cursor = self._query_value("after")
        try:
            while not self.server._shutting_down:
                with self.server.ask_lock:
                    msgs = list(self.server.web_chat_preview_messages)
                pos = (
                    int(cursor.removeprefix("preview-stream:"))
                    if cursor.startswith("preview-stream:")
                    and cursor.removeprefix("preview-stream:").isdigit()
                    else 0
                )
                page = {
                    "status": "ok",
                    "messages": msgs[min(len(msgs), pos) :],
                    "next_cursor": f"preview-stream:{len(msgs)}",
                    "has_more": False,
                    **self._threads().live_states(datetime.now(timezone.utc)),
                    "team_activity": {"members": self._members()},
                    "transient_actions": [],
                }
                self.wfile.write(b"data: " + json.dumps(page, sort_keys=True).encode("utf-8") + b"\n\n")
                self.wfile.flush()
                cursor = str(page["next_cursor"])
                with self.server._stream_cond:
                    if self.server._shutting_down:
                        return
                    self.server._stream_cond.wait(timeout=STREAM_HEARTBEAT_SECONDS)
        except ConnectionError:
            return

    def _write_live_progress(self, sample_key: str) -> None:
        with self.server.ask_lock:
            snap = copy.deepcopy(self.server.ask_live_progress.get(sample_key))
        if snap is not None:
            self._write_json(snap)
            return
        super()._write_live_progress(sample_key)

    def _handle_get_ask_thread(self) -> None:
        if not self._require_session():
            return
        with self.server.ask_lock:
            existing = copy.deepcopy(self.server.ask_session)
            if existing is not None and not self._threads().owns(existing["session_key"]):
                existing = None
        self._write_json(
            {
                "status": "ok",
                "canonical_user_id": OWNER,
                "session": existing,
                "event_cursor": self._event_cursor(),
            }
        )

    def _handle_ensure_ask_thread(self) -> None:
        if not self._require_session():
            return
        if self.headers.get("X-UA-Permission-CSRF") != WEB_CHAT_PREVIEW_CSRF_TOKEN:
            self._write_error(HTTPStatus.FORBIDDEN, "Missing or invalid permission CSRF token.")
            return
        with self.server.ask_lock:
            existing = self.server.ask_session
            created = False
            reopened = False
            if existing is None or not self._threads().owns(existing["session_key"]):
                now = datetime.now(timezone.utc)
                created_row = self._threads().new_thread(now)
                ask_key = str(created_row["session_key"])
                self._threads().rename(ask_key, ASK_THREAD_ALIAS)
                existing = {
                    "session_key": ask_key,
                    "session_alias": ASK_THREAD_ALIAS,
                    "conversation_id": created_row["conversation_id"],
                    "updated_at": created_row["updated_at"],
                    "parallel_thread": created_row["parallel_thread"],
                }
                self.server.ask_session = existing
                created = True
            session_copy = copy.deepcopy(existing)
        self._write_json(
            {
                "status": "ok",
                "canonical_user_id": OWNER,
                "session": session_copy,
                "created": created,
                "reopened": reopened,
                "event_cursor": self._event_cursor(),
            },
            status=HTTPStatus.CREATED if created else HTTPStatus.OK,
        )

    def _handle_ask_history(self) -> None:
        if not self._require_session():
            return
        self._write_json(self.server.knowledge_state.list_ask_history())

    def _handle_new_ask_conversation(self) -> None:
        if not self._require_session():
            return
        if self.headers.get("X-UA-Permission-CSRF") != WEB_CHAT_PREVIEW_CSRF_TOKEN:
            self._write_error(HTTPStatus.FORBIDDEN, "Missing or invalid permission CSRF token.")
            return
        body = self._read_json()
        if body is None:
            return
        requested_key = str(body.get("session_key") or "").strip()
        with self.server.ask_lock:
            current = copy.deepcopy(self.server.ask_session)
            target_key = requested_key or (current["session_key"] if current else "")
            if target_key and target_key in self.server.saved_ask_sessions:
                saved_info = self.server.saved_ask_sessions[target_key]
                fresh = self._ensure_fresh_ask_session_locked()
                self._write_json(
                    {
                        "status": "ok",
                        "canonical_user_id": OWNER,
                        "saved": True,
                        "already_saved": True,
                        "saved_page": saved_info["saved_knowledge_page"],
                        "saved_page_slug": saved_info["saved_page_slug"],
                        "saved_page_url": saved_info["saved_knowledge_url"],
                        "previous_session_key": target_key,
                        "part_count": int(saved_info.get("part_count") or 1),
                        "message_count": int(saved_info.get("message_count") or 0),
                        "redacted_count": 0,
                        "session": copy.deepcopy(fresh),
                        "event_cursor": self._event_cursor(),
                    }
                )
                return
            active_turn = self.server.ask_active_turns.get(target_key) if target_key else None
            if active_turn is not None and not active_turn.is_set():
                self._write_json(
                    {
                        "status": "refused",
                        "error": {
                            "code": "request_open",
                            "message": "Wait for the current answer to finish before starting a new conversation.",
                        },
                    },
                    status=HTTPStatus.CONFLICT,
                )
                return
            raw_msgs = [
                copy.deepcopy(m)
                for m in self.server.web_chat_preview_messages
                if target_key and m.get("session_key") == target_key
            ]
            now = datetime.now(timezone.utc)
            created_iso = str(
                (current or {}).get("updated_at")
                or (raw_msgs[0].get("created_at_utc") if raw_msgs else now.isoformat())
            )
            session_record = SessionRecord(
                session_key=target_key or "website:web-chat:ask-empty",
                session_alias=str((current or {}).get("session_alias") or ASK_THREAD_ALIAS),
                conversation_id=str((current or {}).get("conversation_id") or "conv_ask_preview"),
                last_task_id=None,
                manager_agent_id="team_lead",
                channel_name="website",
                user_id=OWNER,
                chat_id="web-chat",
                thread_id=None,
                status="active",
                created_at=created_iso,
                updated_at=now.isoformat(),
                owner_canonical_user_id=OWNER,
            )
            transcript_msgs: list[GatewayTranscriptMessage] = []
            for m in raw_msgs:
                raw_sum = m.get("knowledge_view_summary")
                kv_summary = (
                    TranscriptKnowledgeViewSummary(
                        page=str(raw_sum.get("page") or ""),
                        revision=int(raw_sum.get("revision") or 0),
                        title=str(raw_sum.get("title") or ""),
                        section_heading=raw_sum.get("section_heading"),
                        section_slug=raw_sum.get("section_slug"),
                        section_pinned=bool(raw_sum.get("section_pinned")),
                        block_count=int(raw_sum.get("block_count") or 0),
                        selection_char_count=int(raw_sum.get("selection_char_count") or 0),
                    )
                    if isinstance(raw_sum, dict) and raw_sum.get("page")
                    else None
                )
                msg_id = str(m.get("message_id") or "")
                transcript_msgs.append(
                    GatewayTranscriptMessage(
                        schema_version=1,
                        message_id=msg_id,
                        session_key=str(m.get("session_key") or ""),
                        conversation_id=str(m.get("conversation_id") or ""),
                        owner_canonical_user_id=OWNER,
                        channel_name="website",
                        chat_id="web-chat",
                        session_sequence=int(m.get("session_sequence") or 0),
                        event_sequence=int(m.get("event_sequence") or 0),
                        role=str(m.get("role") or ""),
                        content=str(m.get("content") or ""),
                        message_type=str(m.get("message_type") or ""),
                        message_level=str(m.get("message_level") or "normal"),
                        correlation_id=str(m.get("correlation_id") or "") or None,
                        source_kind="preview",
                        source_id=msg_id,
                        idempotency_key=msg_id,
                        attachment_references=(),
                        delivery_status=str(m.get("delivery_status") or "delivered"),
                        reply_to_message_id=None,
                        created_at_utc=str(m.get("created_at_utc") or now.isoformat()),
                        knowledge_view_summary=kv_summary,
                    )
                )
            built = build_ask_conversation_pages(session=session_record, messages=transcript_msgs)
            if built is not None:
                self.server.knowledge_state.save_ask_pages(list(built.parts_in_save_order()))
                primary = built.parts[0]
                saved_ref = f"personal/{primary.slug}"
                saved_url = f"/knowledge?space=personal&page={urllib_parse.quote(primary.slug, safe='')}"
                if target_key:
                    self.server.saved_ask_sessions[target_key] = {
                        "saved_knowledge_page": saved_ref,
                        "saved_page_slug": primary.slug,
                        "saved_knowledge_url": saved_url,
                        "part_count": str(len(built.parts)),
                        "message_count": str(built.ordinary_message_count),
                    }
                fresh = self._ensure_fresh_ask_session_locked(force_new=True)
                result_payload = {
                    "status": "ok",
                    "canonical_user_id": OWNER,
                    "saved": True,
                    "already_saved": False,
                    "saved_page": saved_ref,
                    "saved_page_slug": primary.slug,
                    "saved_page_url": saved_url,
                    "previous_session_key": target_key,
                    "part_count": len(built.parts),
                    "message_count": built.ordinary_message_count,
                    "redacted_count": len(built.redacted_message_ids),
                    "session": copy.deepcopy(fresh),
                    "event_cursor": self._event_cursor(),
                }
            else:
                fresh = self._ensure_fresh_ask_session_locked(force_new=False)
                result_payload = {
                    "status": "ok",
                    "canonical_user_id": OWNER,
                    "saved": False,
                    "already_saved": False,
                    "saved_page": None,
                    "saved_page_slug": None,
                    "saved_page_url": None,
                    "previous_session_key": target_key or None,
                    "part_count": 0,
                    "message_count": 0,
                    "redacted_count": 0,
                    "session": copy.deepcopy(fresh),
                    "event_cursor": self._event_cursor(),
                }
        self.server.notify_stream_event()
        self._write_json(result_payload)

    def _ensure_fresh_ask_session_locked(self, *, force_new: bool = False) -> dict[str, Any]:
        existing = self.server.ask_session
        if (
            not force_new
            and existing is not None
            and existing["session_key"] not in self.server.saved_ask_sessions
            and self._threads().owns(existing["session_key"])
        ):
            return existing
        now = datetime.now(timezone.utc)
        created_row = self._threads().new_thread(now)
        ask_key = str(created_row["session_key"])
        self._threads().rename(ask_key, ASK_THREAD_ALIAS)
        fresh = {
            "session_key": ask_key,
            "session_alias": ASK_THREAD_ALIAS,
            "conversation_id": created_row["conversation_id"],
            "updated_at": created_row["updated_at"],
            "parallel_thread": created_row["parallel_thread"],
        }
        self.server.ask_session = fresh
        return fresh

    def _handle_knowledge_chat(self) -> None:
        if not self._require_session():
            return
        payload = self._read_json()
        if payload is None:
            return
        message = str(payload.get("message") or "").strip()
        if not message:
            self._write_json(
                {"status": "error", "message": "message is required."},
                status=HTTPStatus.BAD_REQUEST,
            )
            return

        raw_view = payload.get("knowledge_view")
        validated_view: KnowledgeView | None = None
        if raw_view is not None:
            if not isinstance(raw_view, dict):
                self._write_error(HTTPStatus.BAD_REQUEST, "knowledge_view must be a JSON object.")
                return
            try:
                validated_view = decode_knowledge_view(raw_view)
            except Exception as exc:
                self._write_error(HTTPStatus.BAD_REQUEST, f"Invalid knowledge_view: {exc}")
                return
            readable, _ = self.server.knowledge_state.can_read_page_revision(
                validated_view.page, validated_view.revision
            )
            if not readable:
                self._write_error(
                    HTTPStatus.NOT_FOUND,
                    f"Page {validated_view.page} at revision {validated_view.revision} was not found.",
                )
                return

        simulate_timeout = "[simulate-timeout]" in message
        simulate_slow = "[simulate-slow]" in message
        turn_delay = 1.4 if simulate_slow else (0.45 if simulate_timeout else 0.35)

        requested_key = str(payload.get("session_key") or "").strip()
        with self.server.ask_lock:
            saved_locked = (
                self.server.saved_ask_sessions.get(requested_key) if requested_key else None
            )
        if saved_locked is not None:
            self._write_json(
                {
                    "status": "refused",
                    "code": "thread_saved",
                    "error": {
                        "code": "thread_saved",
                        "message": "This Ask conversation was saved to a knowledge page and can no longer receive messages.",
                    },
                    "saved_knowledge_page": saved_locked["saved_knowledge_page"],
                    "saved_knowledge_url": saved_locked["saved_knowledge_url"],
                },
                status=HTTPStatus.CONFLICT,
            )
            return
        is_guidance = False
        turn_done: threading.Event | None = None
        with self.server.ask_lock:
            ask_session = copy.deepcopy(self.server.ask_session)
            is_ask_thread = bool(ask_session and requested_key == ask_session["session_key"])
            session_key = requested_key or (
                ask_session["session_key"] if ask_session else "website:web-chat:dev"
            )
            conversation_id = (
                str(ask_session["conversation_id"])
                if is_ask_thread and ask_session
                else "conversation_" + session_key.rsplit(":", 1)[-1]
            )
            cid = str(payload.get("client_request_id") or f"preview-ask-{len(self.server.web_chat_preview_messages) + 1}")
            now_iso = datetime.now(timezone.utc).isoformat()
            seq = len(self.server.web_chat_preview_messages) + 1
            view_summary = (
                summarize_knowledge_view(validated_view)
                if validated_view is not None
                else None
            )
            user_msg = {
                "schema_version": 1,
                "message_id": f"{cid}:user",
                "client_request_id": cid,
                "session_key": session_key,
                "conversation_id": conversation_id,
                "session_sequence": seq,
                "event_sequence": seq,
                "role": "user",
                "content": message,
                "message_type": "user_message",
                "message_level": "normal",
                "correlation_id": cid,
                "attachments": [],
                "delivery_status": "delivered",
                "created_at_utc": now_iso,
                "knowledge_view_summary": (
                    asdict(view_summary) if view_summary is not None else None
                ),
            }
            self.server.web_chat_preview_messages.append(user_msg)
            sample = self._threads()._samples.get(session_key)
            if sample is not None:
                sample.turns.append(("user", message, 0))
                self._threads()._refresh(sample)
            encoded_view = encode_knowledge_view(validated_view) if validated_view is not None else None
            self.server.recorded_ask_requests.append(
                {
                    "session_key": session_key,
                    "message": message,
                    "client_request_id": cid,
                    "knowledge_view": encoded_view,
                }
            )
            existing_turn = self.server.ask_active_turns.get(session_key)
            if existing_turn is not None and not existing_turn.is_set():
                # F1: Mid-turn follow-up guidance while the first POST is still blocked.
                is_guidance = True
                ack_seq = len(self.server.web_chat_preview_messages) + 1
                guidance_ack = {
                    "schema_version": 1,
                    "message_id": f"{cid}:guidance-ack",
                    "client_request_id": None,
                    "session_key": session_key,
                    "conversation_id": conversation_id,
                    "session_sequence": ack_seq,
                    "event_sequence": ack_seq,
                    "role": "system",
                    "content": "Guidance forwarded to Team lead.",
                    "message_type": "guidance",
                    "message_level": "normal",
                    "correlation_id": cid,
                    "attachments": [],
                    "delivery_status": "delivered",
                    "created_at_utc": now_iso,
                }
                self.server.web_chat_preview_messages.append(guidance_ack)
                event_cursor = f"preview-stream:{len(self.server.web_chat_preview_messages)}"
            else:
                turn_done = threading.Event()
                self.server.ask_active_turns[session_key] = turn_done
                step_summary = (
                    f"Reading {validated_view.page} (r{validated_view.revision})."
                    if validated_view is not None
                    else "Reading your Knowledge Base."
                )
                self.server.ask_live_progress[session_key] = {
                    "status": "ok",
                    "active": True,
                    "session_key": session_key,
                    "conversation_id": conversation_id,
                    "top_level_task_id": f"task-{cid}",
                    "stage": "running",
                    "delegated_total": 0,
                    "delegated_responded": 0,
                    "source": "live",
                    "steps": [
                        {
                            "id": f"{cid}:step-1",
                            "kind": "step",
                            "activity_type": "tool_phase",
                            "stage": "running",
                            "summary": step_summary,
                            "created_at": now_iso,
                        }
                    ],
                }
                event_cursor = f"preview-stream:{len(self.server.web_chat_preview_messages)}"

        self.server.notify_stream_event()

        if is_guidance:
            response_payload: dict[str, Any] = {
                "status": "ok",
                "session_key": session_key,
                "conversation_id": conversation_id,
                "messages": [user_msg, guidance_ack],
                "event_cursor": event_cursor,
                "knowledge_view_sent": validated_view is not None,
            }
            if encoded_view is not None:
                response_payload["knowledge_view"] = encoded_view
            self._write_json(response_payload)
            return

        reply_holder: list[dict[str, Any]] = []
        assert turn_done is not None

        def _deliver_reply() -> None:
            try:
                if self.server._shutting_down:
                    return
                created_proposal: dict[str, Any] | None = None
                lowered = message.lower()
                if validated_view is not None and ("suggest" in lowered or "propose" in lowered):
                    space_name, slug = validated_view.page.split("/", 1)
                    created_proposal = self.server.knowledge_state.add_ask_proposal(
                        space=space_name,
                        page_slug=slug,
                        section_heading=validated_view.section_heading or "",
                    )
                reply_text = _build_ask_reply_text(
                    message,
                    validated_view,
                    created_proposal=created_proposal,
                )
                reply_iso = datetime.now(timezone.utc).isoformat()
                with self.server.ask_lock:
                    reply_seq = len(self.server.web_chat_preview_messages) + 1
                    reply_msg = {
                        "schema_version": 1,
                        "message_id": f"{cid}:reply",
                        "client_request_id": None,
                        "session_key": session_key,
                        "conversation_id": conversation_id,
                        "session_sequence": reply_seq,
                        "event_sequence": reply_seq,
                        "role": "assistant",
                        "content": reply_text,
                        "message_type": "assistant_message",
                        "message_level": "normal",
                        "correlation_id": cid,
                        "attachments": [],
                        "delivery_status": "delivered",
                        "created_at_utc": reply_iso,
                    }
                    self.server.web_chat_preview_messages.append(reply_msg)
                    reply_holder.append(reply_msg)
                    sample_inner = self._threads()._samples.get(session_key)
                    if sample_inner is not None:
                        sample_inner.turns.append(("assistant", reply_text, 0))
                        self._threads()._refresh(sample_inner)
                    self.server.ask_live_progress.pop(session_key, None)
                    if self.server.ask_active_turns.get(session_key) is turn_done:
                        self.server.ask_active_turns.pop(session_key, None)
                self.server.notify_stream_event()
            finally:
                turn_done.set()

        timer = threading.Timer(turn_delay, _deliver_reply)
        timer.daemon = True
        with self.server.ask_lock:
            self.server._pending_timers.append(timer)
        timer.start()

        if simulate_timeout:
            # F1: Match real gateway HTTP 504 after accepting and dispatching the task.
            self._write_error(HTTPStatus.GATEWAY_TIMEOUT, "Timed out waiting for Team lead response.")
            return

        # F1: Hold POST /api/web-chat/chat open until Team lead finishes (matching real gateway).
        turn_done.wait(timeout=max(5.0, turn_delay + 4.0))
        with self.server.ask_lock:
            final_cursor = f"preview-stream:{len(self.server.web_chat_preview_messages)}"
        returned_messages = [user_msg] + reply_holder
        response_payload = {
            "status": "ok",
            "session_key": session_key,
            "conversation_id": conversation_id,
            "messages": returned_messages,
            "event_cursor": final_cursor,
            "knowledge_view_sent": validated_view is not None,
        }
        if encoded_view is not None:
            response_payload["knowledge_view"] = encoded_view
        self._write_json(response_payload)

    def _send_headers(self, headers: dict[str, str]) -> None:
        for key, value in headers.items():
            if key.lower() not in _FIXTURE_OWNED_HEADERS:
                self.send_header(key, value)

    def _write_error(self, status: HTTPStatus, message: str) -> None:
        self._write_json({"status": "error", "message": message}, status=status)

    def _require_session_key(self, raw_session_key: object) -> bool:
        if str(raw_session_key or "").strip():
            return True
        self._write_error(HTTPStatus.BAD_REQUEST, "session_key is required.")
        return False

    def _serve_workspace_shell(self) -> None:
        try:
            body = safe_open.read_bytes(
                self.server.knowledge_bundle_dir, ("index.html",), max_bytes=KNOWLEDGE_ASSET_MAX_BYTES
            )
        except safe_open.UnsafePath:
            self._write_error(
                HTTPStatus.SERVICE_UNAVAILABLE,
                "The compiled /knowledge bundle is missing; run `npm --prefix knowledge_ui run build`.",
            )
            return
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self._send_headers(knowledge_shell_headers())
        self.end_headers()
        self.wfile.write(body)

    def _serve_workspace_asset(self, route: str) -> None:
        parsed = parse_knowledge_asset_request(self.path, route.removeprefix(KNOWLEDGE_ASSETS_PREFIX + "/"))
        if parsed is None:
            self.send_error(HTTPStatus.NOT_FOUND, "Asset not found.")
            return
        parts, content_type = parsed
        try:
            data = safe_open.read_bytes(self.server.knowledge_bundle_dir, parts, max_bytes=KNOWLEDGE_ASSET_MAX_BYTES)
        except safe_open.UnsafePath:
            self.send_error(HTTPStatus.NOT_FOUND, "Asset not found.")
            return
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Length", str(len(data)))
        self._send_headers(knowledge_asset_headers(content_type))
        self.end_headers()
        self.wfile.write(data)

    def _write_knowledge_export(self) -> None:
        if not self._require_session():
            return
        query = urllib_parse.parse_qs(urllib_parse.urlparse(self.path).query)
        if not self._require_session_key((query.get("session_key") or [""])[0]):
            return
        try:
            zip_bytes, headers = self.server.knowledge_state.build_export(query)
        except ExportSizeLimitError as exc:
            self._write_json(
                {"status": "refused", "error": {"code": "export_too_large", "message": str(exc)}},
                status=HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
            )
            return
        except KnowledgeExportError as exc:
            self._write_json(
                {"status": "refused", "error": {"code": "export_failed", "message": str(exc)}},
                status=HTTPStatus.UNPROCESSABLE_ENTITY,
            )
            return
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "application/zip")
        self.send_header("Content-Length", str(len(zip_bytes)))
        self._send_headers(headers)
        self.end_headers()
        self.wfile.write(zip_bytes)

    def _write_knowledge_read(self, route: str) -> None:
        if not self._require_session():
            return
        query = urllib_parse.parse_qs(urllib_parse.urlparse(self.path).query)
        if route != f"{KNOWLEDGE_PREFIX}/access" and not self._require_session_key(
            (query.get("session_key") or [""])[0]
        ):
            return
        payload = self.server.knowledge_state.answer_get(route, query)
        if payload is None:
            self._write_json(
                {"status": "refused", "error": {"code": "not_found", "message": "There is no such page."}},
                status=HTTPStatus.NOT_FOUND,
            )
            return
        self._write_json(payload)

    def _write_knowledge_change(self, route: str) -> None:
        if not self._require_session():
            return
        if self.headers.get("X-UA-Permission-CSRF") != WEB_CHAT_PREVIEW_CSRF_TOKEN:
            self._write_error(HTTPStatus.FORBIDDEN, "Missing or invalid permission CSRF token.")
            return
        body = self._read_json()
        if body is None:
            return
        if not self._require_session_key(body.get("session_key")):
            return
        answered = self.server.knowledge_state.answer_post(route, body)
        if answered is None:
            self._write_error(HTTPStatus.NOT_FOUND, "There is no such change.")
            return
        status, payload = answered
        self._write_json(payload, status=status)


def start_knowledge_fixture(
    port: int = 0,
    asset_root: Path = DEFAULT_ASSET_ROOT,
    knowledge_bundle_dir: Path = KNOWLEDGE_APP_ASSET_ROOT,
) -> tuple[KnowledgeFixtureServer, threading.Thread]:
    """Start a ``KnowledgeFixtureServer`` on localhost and return ``(server, thread)``.

    ``knowledge_bundle_dir`` defaults to the committed ``/knowledge`` bundle, which
    ``scripts/check_knowledge_bundle.py`` keeps in step with ``knowledge_ui/``.
    """

    server = KnowledgeFixtureServer(
        ("127.0.0.1", port),
        partial(KnowledgeFixtureHandler, directory=str(asset_root.resolve())),  # type: ignore[arg-type]
        knowledge_bundle_dir=knowledge_bundle_dir.expanduser().resolve(),
    )
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread
