from __future__ import annotations
import hashlib
import logging
import re
from urllib.parse import urlsplit
from ua_kernel.instance_layout import InstanceLayout
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from aiohttp import web
from assistant_gateway.interactive_apps.host_ports import (
    InternalWebsiteHostEnvironment,
    InteractiveAppRuntimeContext,
)
from id_generation import new_id
from secure_tools.broker_pages import policy_origin
from custom_messages.contracts.chat_commands import LINK_COMMAND, SETUP_COMMAND, UPGRADE_COMMAND
from ua_kernel.chat_commands import ACCOUNTS_COMMAND
from user_docs.published_sites import PublishedSiteStore

"""Local website host for generated single-page assistant artifacts."""

LOGGER = logging.getLogger(__name__)


def require_website_runtime(
    runtime: InteractiveAppRuntimeContext | None,
) -> InteractiveAppRuntimeContext:
    """Fail explicitly if a host exposes runtime routes before binding services."""
    if runtime is None:
        raise web.HTTPServiceUnavailable(
            text="Web Chat runtime services are unavailable."
        )
    return runtime


_CLIENT_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$")

_WEB_CHAT_ROUTE = "/webchat"
KNOWLEDGE_WORKSPACE_ROUTE = "/knowledge"
KNOWLEDGE_ASSETS_PREFIX = "/knowledge-assets"

_WEB_CHAT_SESSION_COOKIE = "ua_web_chat_session"

_WEB_CHAT_SESSION_TTL_SECONDS = 12 * 60 * 60

_WEB_CHAT_CSP = "; ".join(
    (
        "default-src 'self'",
        "base-uri 'none'",
        "connect-src 'self'",
        "font-src 'self'",
        "form-action 'self'",
        "frame-src 'self'",
        "frame-ancestors 'none'",
        "img-src 'self' data: blob:",
        "media-src 'self' blob:",
        "object-src 'none'",
        "script-src 'self'",
        # Existing chat canvas and tooltip positioning use narrow dynamic style
        # attributes. Agent-provided content is escaped before markup rendering.
        "style-src 'self' 'unsafe-inline'",
    )
)

KNOWLEDGE_CSP = "; ".join(
    (
        "default-src 'self'",
        "base-uri 'none'",
        "connect-src 'self'",
        "font-src 'self'",
        "form-action 'self'",
        "frame-src 'none'",
        "frame-ancestors 'none'",
        "img-src 'self' data: blob:",
        "object-src 'none'",
        "script-src 'self'",
        # Narrow inline styles are required by KaTeX glyph layout and Mermaid SVG styling;
        # scripts remain strictly self-hosted and user Markdown HTML is escaped/sanitized.
        "style-src 'self' 'unsafe-inline'",
    )
)

KNOWLEDGE_ASSET_MAX_BYTES = 20 * 1024 * 1024
_KNOWLEDGE_ASSET_CONTENT_TYPES: dict[str, str] = {
    ".js": "application/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".woff2": "font/woff2",
    ".woff": "font/woff",
    ".ttf": "font/ttf",
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".ico": "image/x-icon",
    ".txt": "text/plain; charset=utf-8",
}
_KNOWLEDGE_RAW_PATH_FORBIDDEN = ("..", "\\", "%2e", "%2f", "%5c", "%00")


def knowledge_shell_headers() -> dict[str, str]:
    """Security headers shared by the gateway and the browser-test fixture for ``/knowledge``."""

    return {
        "Cache-Control": "no-store",
        "Content-Security-Policy": KNOWLEDGE_CSP,
        "Referrer-Policy": "no-referrer",
        "X-Content-Type-Options": "nosniff",
        "X-Frame-Options": "DENY",
    }


def knowledge_asset_headers(content_type: str) -> dict[str, str]:
    """Response headers shared by the gateway and the browser-test fixture for ``/knowledge-assets/*``."""

    return {
        "Content-Type": content_type,
        "Cache-Control": "no-store",
        "Cross-Origin-Resource-Policy": "same-origin",
        "Referrer-Policy": "no-referrer",
        "X-Content-Type-Options": "nosniff",
    }



def web_chat_csp(broker_public_base_url: str | None) -> str:
    """The Web Chat page's Content-Security-Policy: ``_WEB_CHAT_CSP`` plus the broker's origin in ``frame-src``.

    Web Chat shows the broker's pages inside the conversation as sandboxed
    frames (assets/broker_card.js), so the broker's public origin, and nothing
    broader, may be framed. The origin is rebuilt from checked parts
    (``secure_tools.broker_pages.policy_origin``); an address that could change
    the policy is left out with a warning, and broker cards then cannot load,
    so Web Chat offers their pages in their own tab.
    """

    origin = policy_origin(broker_public_base_url)
    if origin is None:
        if str(broker_public_base_url or "").strip():
            LOGGER.warning(
                "The broker's public address is not a plain http(s) address; Web Chat will not show broker pages "
                "inside the chat. event=web_chat_broker_frame_origin_unusable",
            )
        return _WEB_CHAT_CSP
    return _WEB_CHAT_CSP.replace("frame-src 'self'", f"frame-src 'self' {origin}", 1)


_WORKSPACE_HTML_PREVIEW_CSP = "; ".join(
    (
        "sandbox",
        "default-src 'none'",
        "base-uri 'none'",
        "connect-src 'none'",
        "font-src data:",
        "form-action 'none'",
        "frame-src 'none'",
        "frame-ancestors 'self'",
        "img-src data:",
        "media-src 'none'",
        "object-src 'none'",
        "script-src 'none'",
        "style-src 'unsafe-inline'",
    )
)

_WEB_CHAT_ALLOWED_COMMANDS = {
    "/help",
    "/docs",
    "/tour",
    "/auth",
    LINK_COMMAND,
    ACCOUNTS_COMMAND,
    SETUP_COMMAND,
    "/access",
    "/user",
    "/new",
    "/objectives",
    "/pause",
    "/resume",
    "/stop",
    "/abandon",
    "/delete",
    "/schedules",
    "/mcp",
    "/disable",
    UPGRADE_COMMAND,
}

_WEB_CHAT_COMMAND_NOT_AVAILABLE = (
    "This command is not available in Web Chat. Use /help for supported commands."
)

REPO_ROOT = Path(__file__).resolve().parents[2]

ONBOARDING_ASSET_ROOT = (
    Path(__file__).resolve().parents[1] / "onboarding_web" / "assets"
)
KNOWLEDGE_APP_ASSET_ROOT = ONBOARDING_ASSET_ROOT / "knowledge_app"


def parse_knowledge_asset_request(
    raw_path: str, asset_path: str
) -> tuple[tuple[str, ...], str] | None:
    """Validate a ``/knowledge-assets/`` path against traversal and extension allowlist."""

    if not isinstance(asset_path, str):
        return None
    raw_only = str(raw_path or "").split("?", 1)[0].lower()
    if any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in raw_only):
        return None
    if any(token in raw_only for token in _KNOWLEDGE_RAW_PATH_FORBIDDEN):
        return None
    if not asset_path or asset_path.startswith("/") or asset_path.endswith("/"):
        return None
    if "\\" in asset_path or any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in asset_path):
        return None
    parts = tuple(asset_path.split("/"))
    if any(part in {"", ".", ".."} for part in parts):
        return None
    suffix = Path(parts[-1]).suffix.lower()
    content_type = _KNOWLEDGE_ASSET_CONTENT_TYPES.get(suffix)
    if content_type is None:
        return None
    return parts, content_type


def _has_control_or_whitespace(text: str) -> bool:
    return any(ch.isspace() or ord(ch) < 0x20 or ord(ch) == 0x7F for ch in text)


def normalized_origin(value: str, *, strict_header: bool = False) -> str:
    """Normalize an http(s) origin; ``strict_header=True`` enforces RFC 6454 origin syntax."""

    if not isinstance(value, str):
        return ""
    raw = value if strict_header else value.strip()
    if not raw or _has_control_or_whitespace(raw):
        return ""
    try:
        parsed = urlsplit(raw)
        port = parsed.port
    except ValueError:
        return ""
    scheme = parsed.scheme.lower()
    host = (parsed.hostname or "").lower()
    has_userinfo = parsed.username is not None or parsed.password is not None
    has_extra_parts = strict_header and bool(parsed.path or parsed.query or parsed.fragment)
    if scheme not in {"http", "https"} or not host or has_userinfo or has_extra_parts:
        return ""
    formatted_host = f"[{host}]" if ":" in host else host
    return f"{scheme}://{formatted_host}" + (f":{port}" if port is not None else "")


def allowed_request_origins(
    request: web.Request,
    environment: InternalWebsiteHostEnvironment,
) -> set[str]:
    """Same-origin set allowed for browser requests to this website instance."""

    origins = {
        normalized_origin(str(environment.base_url or "")),
        normalized_origin(str(environment.public_origin or "")),
        normalized_origin(f"{request.scheme}://{request.host}"),
    }
    origins.discard("")
    return origins


def enforce_same_origin_if_present(
    request: web.Request,
    environment: InternalWebsiteHostEnvironment,
    *,
    error_text: str = "Cross-origin browser requests are not allowed for this action.",
) -> None:
    """Reject cross-origin or cross-site browser requests when Origin or Fetch Metadata is sent."""

    if "Origin" in request.headers:
        origin = normalized_origin(
            str(request.headers.get("Origin") or ""),
            strict_header=True,
        )
        if not origin or origin not in allowed_request_origins(request, environment):
            raise web.HTTPForbidden(text=error_text)
    fetch_site = str(request.headers.get("Sec-Fetch-Site") or "").strip().lower()
    if fetch_site and fetch_site != "same-origin":
        raise web.HTTPForbidden(text=error_text)

DOCKER_COMPOSE_SETUP_PATH = REPO_ROOT / "docker-compose-setup.html"

WEB_CHAT_MODULE_ASSETS = (
    "chat_submission.mjs",
    "chat_thread_list.mjs",
    "chat_thread_menu.mjs",
    "chat_thread_preview.mjs",
    "chat_thread_references.mjs",
    "chat_thread_status.mjs",
    "agent_trail.mjs",
    "workflow.mjs",
    "workflow_graph.mjs",
    "workflow_card.mjs",
    "workflow.css",
    "browser_lifecycle.mjs",
    "chat_appearance.mjs",
    "chat_attachments.mjs",
    "chat_authentication.mjs",
    "chat_assistant_name.mjs",
    "chat_sign_in.mjs",
    "chat_diagnostics.mjs",
    "chat_runtime_views.mjs",
    "chat_live_events.mjs",
    "chat_live_progress.mjs",
    "chat_attention.mjs",
    "chat_links.mjs",
    "chat_access_review.mjs",
    "chat_transcript_view.mjs",
    "chat_transcript_window.mjs",
    "access_inbox.mjs",
    "access_map.mjs",
    "accounts_view.mjs",
    "workspace_file_actions.mjs",
    "settings_support.mjs",
    "settings_controls.mjs",
    "team_controls.mjs",
    "file_retention_controls.mjs",
    "execution_ssh_controls.mjs",
    "memory_controls.mjs",
    "status_page.mjs",
    "knowledge_page.mjs",
    "knowledge_render.mjs",
    "knowledge_navigation.mjs",
    "activity_mesh.mjs",
    "team_activity.mjs",
    "broker_card.mjs",
)
_CONFIG_EDITOR_ASSETS = {
    *WEB_CHAT_MODULE_ASSETS,
    "agent-mark.png",
    "favicon.ico",
    "styles.css",
    "appearance.js",
    "appearance_customizer.js",
    "metallic_mesh.js",
    "mesh_motion.js",
    "glass_mesh.js",
    "ui_motion.js",
    "intro_word.js",
    "panel_motion.js",
    "chat.js",
    "chat_delivery.js",
    "workspace_browser.js",
    "chat_markdown.js",
    "operational_ids.js",
    "credential_controls.js",
    "action_feedback.js",
    "task_controls.js",
    "pagination.js",
    "config-editor.js",
}


def _operator_ui_asset_version() -> str:
    """Return one content revision shared by the trusted operator UI bundle."""
    digest = hashlib.sha256()
    for asset_name in sorted(_CONFIG_EDITOR_ASSETS):
        digest.update(asset_name.encode("utf-8"))
        digest.update((ONBOARDING_ASSET_ROOT / asset_name).read_bytes())
    return digest.hexdigest()[:16]


def _render_operator_ui_shell(shell_name: str) -> str:
    """Render a shell whose local assets bypass older browser cache entries."""
    markup = (ONBOARDING_ASSET_ROOT / shell_name).read_text(encoding="utf-8")
    revision = _operator_ui_asset_version()
    for asset_name in sorted(_CONFIG_EDITOR_ASSETS):
        markup = markup.replace(
            f'"/{asset_name}"',
            f'"/{asset_name}?v={revision}"',
        )
    return markup


def _load_public_version() -> str:
    version_path = REPO_ROOT / "VERSION"
    try:
        version = version_path.read_text(encoding="utf-8").strip()
    except OSError:
        LOGGER.warning(
            "Unable to read the public version for Web Chat",
            extra={"version_path": str(version_path)},
            exc_info=True,
        )
        return ""
    if not version:
        LOGGER.warning(
            "Public version file is empty; Web Chat will omit the version footer",
            extra={"version_path": str(version_path)},
        )
    return version


PUBLIC_VERSION = _load_public_version()


@dataclass(frozen=True)
class WebChatSession:
    expires_at: float
    auth_kind: str
    permission_csrf_token: str
    canonical_user_id: str | None = None
    display_name: str | None = None
    credential_kind: str = "bootstrap_token"
    enrollment_required: bool = False
    enrollment_label: str = ""
    pending_token_id: str | None = None


def resolve_internal_website_published_sites(
    environment: InternalWebsiteHostEnvironment,
) -> PublishedSiteStore:
    """Page records in state/published_sites; page files in people's folders.

    Both are written only by publish_single_page_site; the host serves a page
    only through its record (user_docs.published_sites).
    """

    return PublishedSiteStore(
        records_dir=InstanceLayout.at(environment.instance_root_path).published_sites_dir,
        workspaces_dir=Path(environment.workspace_path),
    )


def _safe_client_id(raw_value: Any) -> str:
    candidate = str(raw_value or "").strip()
    if candidate and _CLIENT_ID_PATTERN.match(candidate):
        return candidate
    return new_id("browser")


def _payload_bool(value: Any, *, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "on"}
