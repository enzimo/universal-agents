"""Minimal Web Chat HTTP fixture for headless Chromium browser tests.

Replaces the retired onboarding aesthetic preview scripts with a lean test-only
HTTP server that:
- serves ``/webchat`` and all static assets directly from the production asset
  root (``assistant_gateway/onboarding_web/assets``);
- implements only the API routes recorded as exercised by the 5 Chromium
  browser suites (``test_broker_card_browser.py`` and
  ``test_web_chat_*_browser.py``);
- builds payloads through production models and builders
  (``WebChatThreadRecord``, ``web_chat_thread``, ``thread_list_payload``,
  ``web_chat_threads_revision``, ``thread_trail``, ``WebAppearanceV1``,
  ``OnboardingAppearanceSettings``, ``build_web_chat_command_guide_payload``,
  ``build_web_chat_help``, ``card_view_url``, ``GatewayAccessInbox``);
- records any unexpected/unhandled HTTP request on ``server.unhandled_requests``
  so tests fail at teardown instead of passing against a degraded page.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta, timezone
from functools import partial
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import threading
import time
from urllib import parse as urllib_parse

from assistant_gateway.access_inbox import GatewayAccessInbox
from assistant_gateway.application.command_help import (
    build_web_chat_command_guide_payload,
    build_web_chat_help,
)
from assistant_gateway.application.request_agents_service import WorkingAgent, agent_name
from assistant_gateway.application.web_chat_threads import (
    InvalidThreadPlacement,
    NeedsYouReason,
    ThreadListState,
    WebChatThread,
    snooze_wake_time,
    thread_list_payload,
    thread_list_state,
    web_chat_thread,
)
from assistant_gateway.application.website_application import (
    WEB_CHAT_THREAD_ACTION_REFUSAL,
    WebAppearanceV1,
    WebChatThreadAction,
    web_chat_threads_revision,
)
from ua_kernel.gateway_domain.agent_trail import (
    TRAIL_REQUESTS_READ,
    TrailAgent,
    encode_thread_trail,
    thread_trail,
)
from ua_kernel.gateway_domain.request_state import REQUEST_STATUS_WAITING_FOR_CREDENTIAL
from ua_kernel.gateway_domain.sessions import ThreadHiddenAs, WebChatThreadRecord
from custom_messages.contracts.access_v2 import AccessNoticeKind, AccessNoticeV1
from runtime_settings.appearance import (
    DarkMetalAppearanceSettings,
    OnboardingAppearanceSettings,
)
from secure_tools.broker_pages import card_view_url

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ASSET_ROOT = REPO_ROOT / "assistant_gateway" / "onboarding_web" / "assets"
CHAT_ASSET_FILENAME = "chat.html"
WEB_CHAT_SESSION_COOKIE = "ua_web_chat_session"
WEB_CHAT_PREVIEW_SESSION = "dev-preview-session"
WEB_CHAT_PREVIEW_CSRF_TOKEN = "dev-preview-csrf-token"
WEB_CHAT_APPEARANCE_ROUTE = "/api/web-chat/appearance"
WEB_CHAT_PREVIEW_SESSION_KEY = "website:web-chat:dev"
WEB_CHAT_PREVIEW_CONVERSATION_ID = "dev-preview"
PUBLIC_VERSION = (REPO_ROOT / "VERSION").read_text(encoding="utf-8").strip()
STREAM_HEARTBEAT_SECONDS = 2
BROKER_PAGE_ID_PREFIX = "preview-broker-page"
OWNER = "usr_dev_preview"
TEAM_ID = "team_preview"
PROACTIVE_SESSION_KEY = "heartbeat"

# Optional probes that Web Chat JS or browser tests intentionally tolerate as 404.
ALLOWED_UNHANDLED_ROUTES: frozenset[tuple[str, str]] = frozenset(
    {
        ("GET", "/api/web-chat/debug/context-dump"),
        ("GET", "/docs/features/"),
    }
)

Turn = tuple[str, str, int]
AGENT_NAMES = {
    "WebResearchAgent": "Web Research Agent",
    "MemReviewAgent": "Memory Review Agent",
    "InternalImprovementAgent": "Internal Improvement Agent",
    "LedgerAgent": "Ledger Keeper",
    "SecurityAgent": "Security Reviewer",
    "DocsWriterAgent": "Docs Writer",
    "NetworkAgent": "Network Checker",
    "DeployAgent": "Deploy Agent",
}
LEAD = TrailAgent("TeamArchitect", lead=True)


def preview_broker_page(url: str, index: int, *, seconds: int = 15 * 60) -> dict[str, str]:
    """Build one broker page entry for ``server.preview_broker_pages``."""

    now = datetime.now(timezone.utc)
    return {
        "id": f"{BROKER_PAGE_ID_PREFIX}-{index}",
        "url": url,
        "created_at_utc": now.isoformat(),
        "expires_at_utc": datetime.fromtimestamp(now.timestamp() + seconds, timezone.utc).isoformat(),
    }


def _broker_card_action(page: dict[str, str]) -> dict[str, object]:
    return {
        "session_key": WEB_CHAT_PREVIEW_SESSION_KEY,
        "kind": "tool_setup",
        "item_id": f"tool_setup:{page['id']}",
        "request_id": page["id"],
        "correlation_id": page["id"],
        "session_sequence": 1,
        "created_at_utc": page["created_at_utc"],
        "content": (
            "To list your stacks, I need your Portainer API token.\n"
            "What you enter goes straight to the secure broker, never to the agent."
        ),
        "action": {
            "label": "Store your Portainer API token",
            "url": page["url"],
            "expires_at_utc": page["expires_at_utc"],
            "frame_url": card_view_url(page["url"]),
        },
    }


def _agents(*types: str) -> tuple[TrailAgent, ...]:
    return (LEAD, *(TrailAgent(agent_type) for agent_type in types))


@dataclass
class _ThreadSample:
    record: WebChatThreadRecord
    turns: list[Turn] = field(default_factory=list)
    requests: list[tuple[TrailAgent, ...]] = field(default_factory=list)
    working: tuple[str, ...] = ()
    busy: bool = False
    needs_you: NeedsYouReason | None = None
    needs_you_agent_type: str | None = None
    needs_you_agent_lead: bool = False


def _record(session_key: str, title: str, **fields: object) -> WebChatThreadRecord:
    values: dict[str, object] = {
        "session_key": session_key,
        "session_alias": title,
        "conversation_id": "conversation_" + session_key.rsplit(":", 1)[-1],
        "owner_canonical_user_id": OWNER,
        "updated_at": "",
        "first_message_text": title,
        "first_message_attachments_json": "[]",
        "has_messages": True,
    }
    values.update(fields)
    return WebChatThreadRecord(**values)  # type: ignore[arg-type]


def _default_samples(now: datetime) -> list[_ThreadSample]:
    form_open_until = (now + timedelta(minutes=15)).isoformat()
    offsite = [
        ("user", "Can you find three venues within two hours of the office for 20 people in March?", 1500),
        (
            "assistant",
            "Five venues fit; three are within budget: **Lakeside Lodge**, The Old Mill and Pine Hollow.",
            1490,
        ),
        ("system", "Status: idle", 1485),
        ("user", "Yes, and keep the shortlist somewhere the team can see it.", 1480),
        (
            "assistant",
            "I saved the venue shortlist to `team/offsite.md`. Lakeside Lodge and The Old Mill have the 14th free.",
            1470,
        ),
    ]
    return [
        _ThreadSample(
            _record("website:web-chat:approval", "Approve deployment script"),
            [
                ("user", "Roll out the staging nginx config update.", 3),
                ("assistant", "Deploy Agent needs your approval to apply the staging nginx config.", 1),
            ],
            requests=[_agents("DeployAgent")],
            busy=True,
            needs_you=NeedsYouReason.APPROVAL,
            needs_you_agent_type="DeployAgent",
        ),
        _ThreadSample(
            _record(
                "website:web-chat:portainer",
                "Portainer stack health",
                running_request_status=REQUEST_STATUS_WAITING_FOR_CREDENTIAL,
                credential_form_expiries=(form_open_until,),
            ),
            [
                ("user", "Can you check which Portainer stacks are unhealthy?", 2),
                ("assistant", "I need a Portainer API token to read your stacks. I've asked for one below.", 1),
            ],
            requests=[_agents("NetworkAgent")],
        ),
        _ThreadSample(
            _record("website:web-chat:github", "Finish the GitHub sign-in", has_waiting_setup=True),
            [
                ("user", "Open a pull request for the docs fix.", 6),
                ("assistant", "GitHub needs you to sign in first; the setup page is below.", 4),
            ],
            requests=[_agents("DocsWriterAgent"), _agents(), _agents("NetworkAgent")],
        ),
        _ThreadSample(
            _record("website:web-chat:weekly", "Weekly infrastructure report", pinned=True),
            [("assistant", "## Weekly report\n\n- All 14 hosts healthy\n- Disk on nas-2 at 81%", 2880)],
            requests=[_agents("SecurityAgent"), _agents("SecurityAgent", "LedgerAgent")],
        ),
        _ThreadSample(
            _record("website:web-chat:vectors", "Compare vector databases"),
            [("user", "Which of them support hybrid search out of the box?", 0)],
            requests=[_agents("WebResearchAgent"), _agents("WebResearchAgent", "InternalImprovementAgent")],
            working=("WebResearchAgent", "InternalImprovementAgent"),
            busy=True,
        ),
        _ThreadSample(
            _record("website:web-chat:tls", "Renew the TLS certificate", hidden_as=ThreadHiddenAs.SNOOZED.value),
            [
                ("user", "Remind me about the staging certificate.", 300),
                ("assistant", "The staging certificate expires Friday.", 5),
            ],
        ),
        _ThreadSample(
            _record("website:web-chat:onboarding", "Draft onboarding email for new hires"),
            [("assistant", "Here's a draft with the three links new hires ask for most.", 12)],
            requests=[_agents("DocsWriterAgent")],
        ),
        _ThreadSample(
            _record("website:web-chat:backup", "Fix flaky backup job"),
            [
                ("assistant", "The backup now retries twice before it reports a failure.", 190),
                ("user", "Thanks, that did it.", 180),
            ],
            requests=[_agents("InternalImprovementAgent"), _agents()],
        ),
        _ThreadSample(
            _record("website:web-chat:offsite", "Plan the team offsite"),
            list(offsite),
            requests=[_agents()] * 6 + [_agents("WebResearchAgent"), _agents("MemReviewAgent", "LedgerAgent")],
        ),
        _ThreadSample(
            _record("website:web-chat:contracts", "Summarize the vendor contracts"),
            [("assistant", "Two contracts renew in January; both allow 60 days' notice.", 2900)],
            requests=[_agents("LedgerAgent"), _agents()],
            busy=True,
        ),
        _ThreadSample(
            _record("website:web-chat:budget", "Quarterly budget review", hidden_as=ThreadHiddenAs.SNOOZED.value),
            [("assistant", "The draft budget is ready for your review.", 600)],
        ),
        _ThreadSample(
            _record(
                "website:web-chat:newsletter", "Read the security newsletter", hidden_as=ThreadHiddenAs.SNOOZED.value
            ),
            [("assistant", "Three advisories this week; none affect your hosts.", 900)],
        ),
        _ThreadSample(
            _record("website:web-chat:deploy", "Old deployment notes", hidden_as=ThreadHiddenAs.DISMISSED.value),
            [("assistant", "The notes are archived in team/deploy.md.", 5000)],
        ),
        _ThreadSample(
            _record("website:web-chat:printer", "Printer setup", hidden_as=ThreadHiddenAs.DISMISSED.value),
            [("user", "The printer works now, thanks.", 7000)],
        ),
    ]


def _ordinary(role: str, content: str) -> bool:
    return (
        role != "system"
        and not (role == "user" and content.lstrip(" \t\n\r").startswith("/"))
        and bool(content.strip())
    )


class FixtureThreads:
    """In-memory Web Chat threads built through production gateway row and trail functions."""

    def __init__(self, now: datetime) -> None:
        self._started = now
        self._new_threads = 0
        self._samples = {s.record.session_key: s for s in _default_samples(now)}
        for sample in self._samples.values():
            trail = (
                encode_thread_trail(
                    thread_trail(list(reversed(sample.requests[-TRAIL_REQUESTS_READ:])), sample.requests)
                )
                if sample.requests
                else None
            )
            sample.record = replace(sample.record, agent_trail_json=trail)
            self._refresh(sample)
            if sample.record.hidden_as == ThreadHiddenAs.SNOOZED.value:
                woke = sample.record.session_key.endswith(":tls")
                wake = now - timedelta(minutes=1) if woke else now + timedelta(days=1)
                sample.record = replace(
                    sample.record,
                    hidden_until=wake.isoformat(),
                    hidden_at_sequence=0 if woke else sample.record.last_sequence,
                )
            elif sample.record.hidden_as == ThreadHiddenAs.DISMISSED.value:
                sample.record = replace(sample.record, hidden_at_sequence=sample.record.last_sequence)

    def _when(self, minutes: int) -> str:
        return (self._started - timedelta(minutes=minutes)).isoformat()

    def _refresh(self, sample: _ThreadSample) -> None:
        turns = sample.turns
        ordinary = [t for t in turns if _ordinary(t[0], t[1])]
        last = ordinary[-1] if ordinary else None
        sample.record = replace(
            sample.record,
            updated_at=self._when(turns[-1][2]) if turns else self._started.isoformat(),
            last_activity_at=self._when(turns[-1][2]) if turns else None,
            last_sequence=len(turns),
            last_message_role=last[0] if last else None,
            last_message_text=last[1][:400] if last else None,
            last_message_attachments_json="[]" if last else None,
            last_message_at=self._when(last[2]) if last else None,
        )

    def _threads(self, now: datetime) -> list[WebChatThread]:
        threads: list[WebChatThread] = []
        for sample in self._samples.values():
            thread = web_chat_thread(sample.record, proactive_session_key=PROACTIVE_SESSION_KEY, now=now)
            if thread is None:
                continue
            named = {(a.agent_type, a.lead) for req in sample.requests for a in req}
            if sample.needs_you_agent_type:
                named.add((sample.needs_you_agent_type, sample.needs_you_agent_lead))
            names = {t: agent_name(t, is_lead, AGENT_NAMES) for t, is_lead in named}
            working = tuple(WorkingAgent(t, agent_name(t, False, AGENT_NAMES), False) for t in sample.working)
            extra: dict[str, object] = {}
            if sample.needs_you is not None and thread.needs_you is None:
                extra.update(
                    needs_you=sample.needs_you,
                    needs_you_agent_type=sample.needs_you_agent_type,
                    needs_you_agent_lead=sample.needs_you_agent_lead,
                )
            threads.append(replace(thread, working=working, agent_names=names, **extra))  # type: ignore[arg-type]
        return threads

    def rows(self, now: datetime) -> list[dict[str, object]]:
        return [thread_list_payload(t) for t in self._threads(now)]

    def revision(self, now: datetime) -> str:
        return web_chat_threads_revision(self._threads(now))

    def live_states(self, now: datetime) -> dict[str, object]:
        threads = self._threads(now)
        busy = [s.record.session_key for s in self._samples.values() if s.busy]
        return {
            "threads_revision": web_chat_threads_revision(threads),
            "busy_session_keys": busy,
            "open_request_session_keys": busy,
            "working": [
                {
                    "session_key": t.session_key,
                    "agents": [{"agent_type": a.agent_type, "lead": a.lead, "name": a.name} for a in t.working],
                }
                for t in threads
                if t.working
            ],
        }

    def owns(self, session_key: str) -> bool:
        return session_key in self._samples

    def new_thread(self, now: datetime) -> dict[str, object]:
        self._new_threads += 1
        session_key = f"website:web-chat:new-{self._new_threads}"
        record = _record(session_key, "", first_message_text=None, has_messages=False, updated_at=now.isoformat())
        self._samples[session_key] = _ThreadSample(record)
        return {
            "session_key": session_key,
            "session_alias": record.session_alias,
            "conversation_id": record.conversation_id,
            "title": None,
            "updated_at": record.updated_at,
            "parallel_thread": record.parallel_thread,
        }

    def archive(self, session_key: str) -> bool:
        return self._samples.pop(session_key, None) is not None

    def rename(self, session_key: str, alias: str) -> bool:
        sample = self._samples.get(session_key)
        if sample is None:
            return False
        sample.record = replace(sample.record, session_alias=alias)
        return True

    def place(self, session_key: str, payload: dict[str, object], now: datetime) -> str | None:
        sample = self._samples.get(session_key)
        if sample is None:
            return "Thread not found."
        try:
            action = WebChatThreadAction(str(payload.get("thread_action") or ""))
        except ValueError:
            return WEB_CHAT_THREAD_ACTION_REFUSAL
        record = sample.record
        seen = payload.get("seen_sequence")
        baseline = min(seen, record.last_sequence) if isinstance(seen, int) and not isinstance(seen, bool) else None
        try:
            if action is WebChatThreadAction.PIN:
                record = replace(record, pinned=True, hidden_as=None, hidden_until=None, hidden_at_sequence=None)
            elif action is WebChatThreadAction.UNPIN:
                record = replace(record, pinned=False)
            elif action is WebChatThreadAction.RESTORE:
                record = replace(record, hidden_as=None, hidden_until=None, hidden_at_sequence=None)
            elif action is WebChatThreadAction.CLEAR_WOKE:
                if thread_list_state(record, now=now) is ThreadListState.WOKE:
                    record = replace(record, hidden_as=None, hidden_until=None, hidden_at_sequence=None)
            elif baseline is None or baseline < 0:
                raise InvalidThreadPlacement("Reload the chat and try again.")
            elif action is WebChatThreadAction.SNOOZE:
                wake = snooze_wake_time(payload.get("snooze_until"), now=now)
                record = replace(
                    record,
                    hidden_as=ThreadHiddenAs.SNOOZED.value,
                    hidden_until=wake,
                    hidden_at_sequence=baseline,
                    team_posted_after_hiding=False,
                )
            else:
                record = replace(
                    record,
                    hidden_as=ThreadHiddenAs.DISMISSED.value,
                    hidden_until=None,
                    hidden_at_sequence=baseline,
                )
        except InvalidThreadPlacement as refused:
            return str(refused)
        sample.record = record
        return None

    def history(self, session_key: str, *, limit: int, turn_count: bool) -> dict[str, object] | None:
        sample = self._samples.get(session_key)
        if sample is None:
            return None
        messages: list[dict[str, object]] = [
            {
                "message_id": f"{session_key}:{idx}",
                "session_key": session_key,
                "conversation_id": sample.record.conversation_id,
                "session_sequence": idx,
                "event_sequence": idx,
                "role": role,
                "content": content,
                "message_type": "user_message" if role == "user" else "agent_response",
                "message_level": "normal",
                "attachments": [],
                "delivery_status": "presented",
                "created_at_utc": self._when(minutes),
            }
            for idx, (role, content, minutes) in enumerate(sample.turns, start=1)
        ]
        page: dict[str, object] = {
            "status": "ok",
            "messages": messages[-max(1, limit) :],
            "before_cursor": None,
            "has_more": len(messages) > limit,
        }
        if turn_count:
            page["turn_count"] = sum(1 for r, c, _ in sample.turns if _ordinary(r, c))
        return page


class WebChatFixtureServer(ThreadingHTTPServer):
    """ThreadingHTTPServer that tracks unexpected unhandled requests for teardown assertions."""

    daemon_threads = True

    def __init__(self, server_address: tuple[str, int], handler_class: type[WebChatFixtureHandler]) -> None:
        self.unhandled_requests: list[tuple[str, str]] = []
        self._unhandled_lock = threading.Lock()
        self.preview_broker_pages: list[dict[str, str]] = []
        self.preview_appearance: dict[str, object] | None = None
        self.preview_threads: FixtureThreads = FixtureThreads(datetime.now(timezone.utc))
        self.web_chat_preview_messages: list[dict[str, object]] = []
        super().__init__(server_address, handler_class)

    def record_unhandled(self, method: str, route: str) -> None:
        if (method, route) in ALLOWED_UNHANDLED_ROUTES:
            return
        with self._unhandled_lock:
            self.unhandled_requests.append((method, route))


class WebChatFixtureHandler(SimpleHTTPRequestHandler):
    """Minimal Web Chat HTTP fixture implementing the recorded browser test routes."""

    server: WebChatFixtureServer  # type: ignore[assignment]

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        return

    def end_headers(self) -> None:
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def _query_value(self, name: str, default: str = "") -> str:
        query = urllib_parse.parse_qs(urllib_parse.urlparse(self.path).query)
        return str((query.get(name) or [default])[0])

    def _session_valid(self) -> bool:
        cookie = self.headers.get("Cookie") or ""
        auth = self.headers.get("Authorization") or ""
        header = self.headers.get("X-Web-Chat-Session") or ""
        return (
            f"{WEB_CHAT_SESSION_COOKIE}={WEB_CHAT_PREVIEW_SESSION}" in cookie
            or auth == f"Bearer {WEB_CHAT_PREVIEW_SESSION}"
            or header == WEB_CHAT_PREVIEW_SESSION
        )

    def _require_session(self) -> bool:
        if not self._session_valid():
            self._write_json(
                {"status": "error", "message": "Web Chat session is invalid or expired."},
                status=HTTPStatus.UNAUTHORIZED,
            )
            return False
        return True

    def _threads(self) -> FixtureThreads:
        return self.server.preview_threads

    def _event_cursor(self) -> str:
        return f"preview-stream:{len(self.server.web_chat_preview_messages)}"

    def _default_appearance(self) -> dict[str, object]:
        return {
            "color_mode": "dark",
            "light_colors": ["#082f73", "#ffd60a", "#20f05a", "#ff3030"],
            "light_diffusion": 58,
            "polygon_opacity_low": 20,
            "polygon_opacity_high": 70,
            "polygon_line_color": "#202426",
            "polygon_line_opacity": 8,
            "dynamic_background": True,
            "dark": DarkMetalAppearanceSettings().model_dump(mode="json"),
        }

    def _members(self) -> list[dict[str, object]]:
        now = datetime.now(timezone.utc).isoformat()
        idle = {"key": "available", "label": "Available", "tone": "success"}
        return [
            {
                "agent_id": "preview-manager",
                "name": "Ava",
                "named_agent_type": "TeamArchitect",
                "is_team_lead": True,
                "status": idle,
                "available_skills": ["delegation"],
                "last_seen_at": now,
            },
            {
                "agent_id": "preview-researcher",
                "name": "Atlas",
                "named_agent_type": "WebResearchAgent",
                "is_team_lead": False,
                "status": idle,
                "available_skills": ["web-research"],
                "last_seen_at": now,
            },
        ]

    def _session_payload(self) -> dict[str, object]:
        return {
            "status": "ok",
            "assistant_name": "Ava",
            "session_expires_at": 0,
            "user_bound": True,
            "canonical_user_id": OWNER,
            "display_name": "Preview User",
            "auth_kind": "bootstrap",
            "credential_kind": "bootstrap_token",
            "is_bootstrap_user": True,
            "permanent_token_required": False,
            "permanent_token_status": "complete",
            "enrollment_label": "",
            "permission_csrf_token": WEB_CHAT_PREVIEW_CSRF_TOKEN,
        }

    def _write_json(
        self,
        payload: dict[str, object],
        *,
        status: HTTPStatus = HTTPStatus.OK,
        headers: dict[str, str] | None = None,
    ) -> None:
        body = json.dumps(payload, sort_keys=True).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        for k, v in (headers or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def _read_json(self) -> dict[str, object] | None:
        length = int(self.headers.get("Content-Length") or "0")
        if length <= 0:
            self._write_json({"status": "error", "message": "Missing JSON payload"}, status=HTTPStatus.BAD_REQUEST)
            return None
        try:
            data = json.loads(self.rfile.read(length).decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            self._write_json({"status": "error", "message": "Invalid JSON"}, status=HTTPStatus.BAD_REQUEST)
            return None
        if not isinstance(data, dict):
            self._write_json(
                {"status": "error", "message": "JSON payload must be an object"}, status=HTTPStatus.BAD_REQUEST
            )
            return None
        return data

    def _handle_appearance(self, method: str) -> None:
        if not self._require_session():
            return
        if method == "DELETE":
            self.server.preview_appearance = None
        elif method == "PUT":
            payload = self._read_json()
            if payload is None:
                return
            if not isinstance(payload.get("appearance"), dict):
                self._write_json(
                    {"status": "error", "message": "appearance must be a JSON object."},
                    status=HTTPStatus.BAD_REQUEST,
                )
                return
            try:
                normalized = OnboardingAppearanceSettings.model_validate(payload["appearance"])
                saved = WebAppearanceV1.model_validate(normalized.model_dump(mode="json"))
            except ValueError as exc:
                self._write_json({"status": "error", "message": str(exc)}, status=HTTPStatus.BAD_REQUEST)
                return
            self.server.preview_appearance = saved.model_dump(mode="json", exclude={"schema_version"})
        self._write_json({"status": "ok", "appearance": self.server.preview_appearance})

    def _write_event_stream(self) -> None:
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        cursor = self._query_value("after")
        try:
            while True:
                msgs = self.server.web_chat_preview_messages
                pos = (
                    int(cursor.removeprefix("preview-stream:"))
                    if cursor.startswith("preview-stream:") and cursor.removeprefix("preview-stream:").isdigit()
                    else 0
                )
                page = {
                    "status": "ok",
                    "messages": msgs[min(len(msgs), pos) :],
                    "next_cursor": self._event_cursor(),
                    "has_more": False,
                    **self._threads().live_states(datetime.now(timezone.utc)),
                    "team_activity": {"members": self._members()},
                    "transient_actions": [_broker_card_action(p) for p in self.server.preview_broker_pages],
                }
                self.wfile.write(b"data: " + json.dumps(page, sort_keys=True).encode("utf-8") + b"\n\n")
                self.wfile.flush()
                cursor = str(page["next_cursor"])
                time.sleep(STREAM_HEARTBEAT_SECONDS)
        except ConnectionError:
            return

    def _write_live_progress(self, sample_key: str) -> None:
        now_iso = datetime.now(timezone.utc).isoformat()
        if sample_key == "website:web-chat:vectors":
            steps = [
                {
                    "id": "preview-step-1",
                    "kind": "thinking",
                    "activity_type": "thinking",
                    "stage": "running",
                    "summary": "Comparing candidate vector stores.",
                    "created_at": now_iso,
                },
                {
                    "id": "preview-step-2",
                    "kind": "step",
                    "activity_type": "tool_phase",
                    "stage": "running",
                    "summary": "Inspecting saved benchmark notes.",
                    "created_at": now_iso,
                },
                {
                    "id": "preview-step-3",
                    "kind": "delegation",
                    "activity_type": "delegated",
                    "stage": "delegating",
                    "summary": "Delegated workload profiling to 3 specialists.",
                    "created_at": now_iso,
                },
                {
                    "id": "preview-step-4",
                    "kind": "thinking",
                    "activity_type": "thinking",
                    "stage": "waiting",
                    "summary": "Reviewing the first benchmark report while waiting on the remaining specialists.",
                    "created_at": now_iso,
                },
                {
                    "id": "preview-step-5",
                    "kind": "step",
                    "activity_type": "waiting_on_agent",
                    "stage": "waiting",
                    "summary": "Waiting on specialist agents to finish cost and recall comparisons.",
                    "created_at": now_iso,
                },
                {
                    "id": "preview-step-6",
                    "kind": "thinking",
                    "activity_type": "thinking",
                    "stage": "waiting",
                    "summary": "Preparing a concise recommendation table once all specialist responses arrive.",
                    "created_at": now_iso,
                },
            ]
            self._write_json(
                {
                    "status": "ok",
                    "active": True,
                    "session_key": sample_key,
                    "conversation_id": "conv-vectors",
                    "top_level_task_id": "task-vectors-root",
                    "stage": "waiting",
                    "delegated_total": 3,
                    "delegated_responded": 1,
                    "source": "merged",
                    "steps": steps,
                }
            )
            return
        self._write_json(
            {
                "status": "ok",
                "active": False,
                "session_key": sample_key,
                "conversation_id": None,
                "top_level_task_id": None,
                "stage": None,
                "delegated_total": 0,
                "delegated_responded": 0,
                "source": "idle",
                "steps": [],
            }
        )

    def do_GET(self) -> None:  # noqa: N802
        route = urllib_parse.urlparse(self.path).path
        if route.rstrip("/") == "/webchat":
            body = (Path(self.directory) / CHAT_ASSET_FILENAME).read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if route == "/api/web-chat/settings":
            self._write_json(
                {
                    "assistant_name": "Ava",
                    "version": PUBLIC_VERSION,
                    "appearance": self._default_appearance(),
                    "commands": build_web_chat_command_guide_payload(),
                }
            )
            return
        if route == WEB_CHAT_APPEARANCE_ROUTE:
            self._handle_appearance("GET")
            return
        if route == "/api/web-chat/session":
            if self._require_session():
                self._write_json(self._session_payload())
            return
        if route == "/api/web-chat/status/access":
            if self._require_session():
                self._write_json({"status": "ok", "allowed": True})
            return
        if route == "/api/web-chat/knowledge/access":
            if self._require_session():
                self._write_json({"status": "ok", "enabled": True})
            return
        if route == "/api/web-chat/knowledge/counts":
            if self._require_session():
                self._write_json({"status": "ok", "pending_proposals": 1})
            return
        if route == "/api/web-chat/access-inbox/counts":
            if self._require_session():
                self._write_json({"status": "ok", "decidable_requests": 0, "unread_notices": 1})
            return
        if route == "/api/web-chat/access-inbox":
            if self._require_session():
                now = datetime.now(timezone.utc)
                notice = GatewayAccessInbox.notice_view(
                    AccessNoticeV1(
                        notice_id="notice-preview-model",
                        team_id=TEAM_ID,
                        kind=AccessNoticeKind.MODEL_CHANGED,
                        recipient_person_id=OWNER,
                        title="Ava switched Atlas to a faster model",
                        summary="Web Research Agent now uses a faster model for quick lookups.",
                        created_at_utc=now - timedelta(hours=1),
                    ),
                    read=False,
                )
                self._write_json(
                    {
                        "status": "ok",
                        "reviews": [],
                        "notices": [notice],
                        "notices_offset": 0,
                        "notices_total": 1,
                        "notices_all_total": 1,
                        "unread_notices": 1,
                    }
                )
            return
        if route == "/api/web-chat/events/stream":
            if self._require_session():
                self._write_event_stream()
            return
        if route == "/api/web-chat/sessions":
            if self._require_session():
                now = datetime.now(timezone.utc)
                dev = {
                    "session_key": WEB_CHAT_PREVIEW_SESSION_KEY,
                    "session_alias": "Development Preview",
                    "conversation_id": WEB_CHAT_PREVIEW_CONVERSATION_ID,
                    "title": "Development Preview",
                    "updated_at": now.isoformat(),
                }
                self._write_json(
                    {
                        "status": "ok",
                        "sessions": [dev, *self._threads().rows(now)],
                        "event_cursor": self._event_cursor(),
                        "threads_revision": self._threads().revision(now),
                    }
                )
            return
        if route.startswith("/api/web-chat/sessions/") and route.endswith("/live-progress"):
            if self._require_session():
                key = urllib_parse.unquote(route.removeprefix("/api/web-chat/sessions/").removesuffix("/live-progress"))
                self._write_live_progress(key)
            return
        if route.startswith("/api/web-chat/sessions/") and route.endswith("/messages"):
            if self._require_session():
                key = urllib_parse.unquote(route.removeprefix("/api/web-chat/sessions/").removesuffix("/messages"))
                if self._threads().owns(key):
                    limit_raw = self._query_value("limit", "50")
                    page = self._threads().history(
                        key,
                        limit=int(limit_raw) if limit_raw.isdigit() else 50,
                        turn_count=self._query_value("turn_count", "") == "1",
                    )
                    self._write_json({**(page or {}), "event_cursor": self._event_cursor()})
                    return
                self._write_json(
                    {
                        "status": "ok",
                        "messages": self.server.web_chat_preview_messages,
                        "before_cursor": None,
                        "has_more": False,
                        "event_cursor": self._event_cursor(),
                    }
                )
            return
        asset_path = Path(self.translate_path(self.path))
        if asset_path.is_file():
            super().do_GET()
            return
        self.server.record_unhandled("GET", route)
        self.send_error(HTTPStatus.NOT_FOUND, f"Unhandled fixture route: GET {route}")

    def do_POST(self) -> None:  # noqa: N802
        route = urllib_parse.urlparse(self.path).path
        if route == "/api/web-chat/auth":
            payload = self._read_json()
            if payload is None:
                return
            if not str(payload.get("token") or "").strip():
                self._write_json(
                    {"status": "error", "message": "Enter a Web Chat authentication token."},
                    status=HTTPStatus.UNAUTHORIZED,
                )
                return
            self._write_json(
                self._session_payload(),
                headers={
                    "Set-Cookie": (
                        f"{WEB_CHAT_SESSION_COOKIE}={WEB_CHAT_PREVIEW_SESSION}; "
                        "Path=/; Max-Age=43200; HttpOnly; SameSite=Strict"
                    )
                },
            )
            return
        if route == "/api/web-chat/logout":
            self._write_json(
                {"status": "ok"},
                headers={"Set-Cookie": f"{WEB_CHAT_SESSION_COOKIE}=; Path=/; Max-Age=0; HttpOnly; SameSite=Strict"},
            )
            return
        if route == "/api/web-chat/sessions":
            if self._require_session():
                self._write_json(
                    {
                        "status": "ok",
                        "session": self._threads().new_thread(datetime.now(timezone.utc)),
                        "event_cursor": self._event_cursor(),
                    },
                    status=HTTPStatus.CREATED,
                )
            return
        if route.startswith("/api/web-chat/sessions/") and route.endswith("/archive"):
            if self._require_session():
                key = urllib_parse.unquote(route.removeprefix("/api/web-chat/sessions/").removesuffix("/archive"))
                if not self._threads().archive(key):
                    self._write_json({"status": "error", "message": "Thread not found."}, status=HTTPStatus.NOT_FOUND)
                    return
                self._write_json({"status": "ok"})
            return
        if route == "/api/web-chat/chat":
            if not self._require_session():
                return
            payload = self._read_json()
            if payload is None:
                return
            message = str(payload.get("message") or "").strip()
            if not message:
                self._write_json({"status": "error", "message": "message is required."}, status=HTTPStatus.BAD_REQUEST)
                return
            reply = build_web_chat_help() if message.startswith("/") else "Test fixture reply."
            role = "system" if message.startswith("/") else "assistant"
            cid = str(payload.get("client_request_id") or "preview-request")
            msgs = self.server.web_chat_preview_messages
            existing = [m for m in msgs if m.get("correlation_id") == cid]
            if not existing:
                now_iso = datetime.now(timezone.utc).isoformat()
                seq = len(msgs) + 1
                existing = [
                    {
                        "schema_version": 1,
                        "message_id": f"{cid}:user",
                        "client_request_id": cid,
                        "session_key": WEB_CHAT_PREVIEW_SESSION_KEY,
                        "conversation_id": WEB_CHAT_PREVIEW_CONVERSATION_ID,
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
                    },
                    {
                        "schema_version": 1,
                        "message_id": f"{cid}:reply",
                        "client_request_id": None,
                        "session_key": WEB_CHAT_PREVIEW_SESSION_KEY,
                        "conversation_id": WEB_CHAT_PREVIEW_CONVERSATION_ID,
                        "session_sequence": seq + 1,
                        "event_sequence": seq + 1,
                        "role": role,
                        "content": reply,
                        "message_type": "command" if role == "system" else "assistant_message",
                        "message_level": "normal",
                        "correlation_id": cid,
                        "attachments": [],
                        "delivery_status": "delivered",
                        "created_at_utc": now_iso,
                    },
                ]
                msgs.extend(existing)
            self._write_json(
                {
                    "status": "ok",
                    "session_key": WEB_CHAT_PREVIEW_SESSION_KEY,
                    "conversation_id": WEB_CHAT_PREVIEW_CONVERSATION_ID,
                    "messages": existing,
                    "event_cursor": self._event_cursor(),
                }
            )
            return
        self.server.record_unhandled("POST", route)
        self.send_error(HTTPStatus.NOT_FOUND, f"Unhandled fixture route: POST {route}")

    def do_PUT(self) -> None:  # noqa: N802
        route = urllib_parse.urlparse(self.path).path
        if route == WEB_CHAT_APPEARANCE_ROUTE:
            self._handle_appearance("PUT")
            return
        self.server.record_unhandled("PUT", route)
        self.send_error(HTTPStatus.NOT_FOUND)

    def do_DELETE(self) -> None:  # noqa: N802
        route = urllib_parse.urlparse(self.path).path
        if route == WEB_CHAT_APPEARANCE_ROUTE:
            self._handle_appearance("DELETE")
            return
        self.server.record_unhandled("DELETE", route)
        self.send_error(HTTPStatus.NOT_FOUND)

    def do_PATCH(self) -> None:  # noqa: N802
        route = urllib_parse.urlparse(self.path).path
        if route.startswith("/api/web-chat/sessions/"):
            if not self._require_session():
                return
            payload = self._read_json()
            if payload is None:
                return
            key = urllib_parse.unquote(route.removeprefix("/api/web-chat/sessions/"))
            if "thread_action" in payload:
                if not self._threads().owns(key):
                    self._write_json({"status": "error", "message": "Thread not found."}, status=HTTPStatus.NOT_FOUND)
                    return
                refusal = self._threads().place(key, payload, datetime.now(timezone.utc))
                if refusal:
                    self._write_json({"status": "error", "message": refusal}, status=HTTPStatus.BAD_REQUEST)
                    return
                self._write_json({"status": "ok", "thread_action": payload["thread_action"]})
                return
            alias = str(payload.get("session_alias") or payload.get("title") or "").strip()
            if not alias:
                self._write_json(
                    {"status": "error", "message": "Thread name is required."}, status=HTTPStatus.BAD_REQUEST
                )
                return
            if not self._threads().rename(key, alias) and key != WEB_CHAT_PREVIEW_SESSION_KEY:
                self._write_json({"status": "error", "message": "Thread not found."}, status=HTTPStatus.NOT_FOUND)
                return
            self._write_json({"status": "ok", "session_alias": alias})
            return
        self.server.record_unhandled("PATCH", route)
        self.send_error(HTTPStatus.NOT_FOUND)


def build_handler(asset_root: Path = DEFAULT_ASSET_ROOT) -> type[WebChatFixtureHandler]:
    """Return a fixture handler bound to ``asset_root``."""

    return partial(WebChatFixtureHandler, directory=str(asset_root.resolve()))  # type: ignore[return-value]


def start_web_chat_fixture(
    port: int = 0, asset_root: Path = DEFAULT_ASSET_ROOT
) -> tuple[WebChatFixtureServer, threading.Thread]:
    """Start a ``WebChatFixtureServer`` on localhost and return ``(server, thread)``."""

    server = WebChatFixtureServer(("127.0.0.1", port), build_handler(asset_root))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread
