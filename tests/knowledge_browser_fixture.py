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
from datetime import datetime, timezone
from functools import partial
from http import HTTPStatus
from pathlib import Path
import re
import threading
from typing import Any
from urllib import parse as urllib_parse

from assistant_gateway.application.knowledge_health import (
    EXPORT_MAX_PAGES,
    HEALTH_MAX_PAGES,
    summarize_knowledge_health,
)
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
    WEB_CHAT_PREVIEW_CSRF_TOKEN,
    WebChatFixtureHandler,
    WebChatFixtureServer,
)
from ua_kernel import safe_open
from ua_kernel.knowledge.vocabulary import KnowledgeSpace, OPEN_NOTES_READ_LIMIT, PageStatus

KNOWLEDGE_PREFIX = "/api/web-chat/knowledge"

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
            return {**proposal, "body": "", "current": None}
        current = self._detail("team", proposal["page"]) if proposal["kind"] != "create" else None
        return {**proposal, "current": current}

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
            next_rev = int(existing["revision"]) + 1
            new_body = str(body.get("body") if body.get("body") is not None else existing["body"])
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
            target_rev = int(body.get("revision") or 1)
            rev_body = self.revisions.get((space, slug), {}).get(target_rev, existing["body"])
            next_rev = int(existing["revision"]) + 1
            existing["body"] = rev_body
            existing["revision"] = next_rev
            existing["status"] = "active"
            existing["updated_at_utc"] = _utc_now_iso()
            self.revisions.setdefault((space, slug), {})[next_rev] = rev_body
        elif action == "notes":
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
        super().__init__(server_address, handler_class)


class KnowledgeFixtureHandler(WebChatFixtureHandler):
    """Adds the ``/knowledge`` workspace routes to the Web Chat fixture handler."""

    server: KnowledgeFixtureServer  # type: ignore[assignment]

    def do_GET(self) -> None:  # noqa: N802
        route = urllib_parse.urlparse(self.path).path
        if route in {KNOWLEDGE_WORKSPACE_ROUTE, KNOWLEDGE_WORKSPACE_ROUTE + "/"}:
            self._serve_workspace_shell()
            return
        if route.startswith(KNOWLEDGE_ASSETS_PREFIX + "/"):
            self._serve_workspace_asset(route)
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
        if route.startswith(KNOWLEDGE_PREFIX + "/"):
            self._write_knowledge_change(route)
            return
        super().do_POST()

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
