"""Self-contained offline static HTML wiki renderer for knowledge exports.

Uses ``markdown-it-py`` with raw HTML disabled and an explicit URL scheme
allowlist. Every generated HTML page carries a no-inline-script
Content-Security-Policy meta header, stores index filter metadata strictly in
escaped HTML text and ``data-*`` attributes, and ships a fixed ``assets/wiki.js``
with zero interpolated content.
"""

from __future__ import annotations

import html
import logging
import posixpath
import re
import threading
from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Any
from urllib.parse import urlsplit

from markdown_it import MarkdownIt
from markdown_it.rules_core import StateCore
from markdown_it.rules_inline import StateInline
from markdown_it.token import Token

from knowledge_base.export_errors import (
    KnowledgeExportError,
    check_export_cancelled,
    wrap_page_render_error,
)
from knowledge_base.export_links import (
    FOOTNOTE_REF_RE,
    MARKDOWN_MAX_NESTING,
    WIKILINK_RE,
    MarkdownBlockLayout,
    PageTarget,
    classify_markdown_blocks,
    extract_wikilinks,
    footnote_def_rule,
    has_odd_preceding_backslashes,
    match_inline_math_end,
    math_block_rule,
    parse_wikilink_parts,
    precompile_markdown_parser,
    protect_table_wikilinks,
    resolve_redirect_target,
)
from knowledge_base.text import link_targets
from ua_kernel.knowledge.vocabulary import KnowledgeSpace, PageStatus
from visual_language import (
    ComponentValidationError,
    YamlSubsetError,
    load_registry,
    parse_component_yaml,
    parse_front_matter,
    render_component_html,
    strip_front_matter,
)

if TYPE_CHECKING:
    from knowledge_base.exporter import ExportBundle, ExportPage

logger = logging.getLogger(__name__)

_INDEX_CSP = (
    "default-src 'none'; style-src 'self'; script-src 'self'; "
    "img-src 'none'; base-uri 'none'; form-action 'none'"
)
_PAGE_CSP = (
    "default-src 'none'; style-src 'self'; script-src 'none'; "
    "img-src 'none'; base-uri 'none'; form-action 'none'"
)
_ALLOWED_URL_SCHEMES = frozenset({"http", "https", "mailto"})
_DATA_IMAGE_URL_RE = re.compile(r"^data:image/", re.IGNORECASE)
_CALLOUT_RE = re.compile(r"^\[!(NOTE|TIP|IMPORTANT|WARNING|CAUTION)\](?:[ \t]*\n|[ \t]+|$)", re.IGNORECASE)
_TASK_RE = re.compile(r"^\[( |x|X)\](?:[ \t]+|$)")
_TABLE_ALIGN_CLASSES: dict[str, str] = {
    "text-align:left": "align-left",
    "text-align:center": "align-center",
    "text-align:right": "align-right",
}
_CALLOUT_LABELS: dict[str, str] = {
    "note": "Note",
    "tip": "Tip",
    "important": "Important",
    "warning": "Warning",
    "caution": "Caution",
}


def is_safe_export_url(url: str) -> bool:
    """Explicit URL scheme allowlist for static HTML exports (http, https, mailto, relative)."""

    candidate = (url or "").strip()
    if not candidate:
        return False
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in candidate):
        return False
    if candidate.startswith(("//", "/\\", "\\")):
        return False
    scheme = _url_scheme(candidate)
    if scheme is None:
        return False
    if not scheme:
        return True
    return scheme in _ALLOWED_URL_SCHEMES


def _url_scheme(url: str) -> str | None:
    """The lower-case scheme of ``url`` ("" for a relative address), or None when it is not a URL.

    ``urlsplit`` raises ``ValueError`` for an address whose bracketed host is
    not an IP address (``http://[1:2:3]/``) and for a host that changes under
    Unicode normalization. Page text is whatever an agent or a person wrote,
    so such an address is shown as plain text like any other refused link; one
    link must never stop the export of every page.
    """

    try:
        return urlsplit(url).scheme.lower()
    except ValueError:
        return None


def _esc(value: str) -> str:
    return html.escape(value or "", quote=True)


def html_page_relpath(page: ExportPage) -> str:
    """Relative POSIX path of one page's HTML file inside the static export."""

    if page.status is PageStatus.ARCHIVED:
        return f"pages/archived/{page.space.value}/{page.slug}.html"
    return f"pages/{page.space.value}/{page.slug}.html"


def _inline_math_rule(state: StateInline, silent: bool) -> bool:
    pos = state.pos
    end = match_inline_math_end(state.src, pos, state.posMax)
    if end == -1:
        return False
    if not silent:
        token = state.push("offline_math_inline", "code", 0)
        token.content = state.src[pos + 1 : end]
    state.pos = end + 1
    return True


def _wikilink_inline_rule(state: StateInline, silent: bool) -> bool:
    if state.src[state.pos : state.pos + 2] != "[[":
        return False
    match = WIKILINK_RE.match(state.src, state.pos)
    if match is None:
        return False
    if not silent:
        token = state.push("wikilink", "", 0)
        token.meta = {
            "raw": match.group(0),
            "raw_target": match.group(1),
            "raw_label": match.group(2),
        }
    state.pos = match.end()
    return True


def _rewrite_callouts_core(state: StateCore) -> None:
    tokens = state.tokens
    index = 0
    while index < len(tokens):
        if tokens[index].type != "blockquote_open":
            index += 1
            continue
        if (
            index + 2 < len(tokens)
            and tokens[index + 1].type == "paragraph_open"
            and tokens[index + 2].type == "inline"
        ):
            inline_token = tokens[index + 2]
            match = _CALLOUT_RE.match(inline_token.content or "")
            if match:
                kind = match.group(1).lower()
                tokens[index].attrJoin("class", f"callout callout-{kind}")
                title_token = Token("callout_title", "div", 0)
                title_token.content = _CALLOUT_LABELS.get(kind, kind.title())
                stripped = inline_token.content[match.end() :]
                inline_token.content = stripped
                if inline_token.children:
                    _strip_prefix_from_children(inline_token.children, match.end())
                tokens.insert(index + 1, title_token)
                index += 2
                continue
        index += 1


def _strip_prefix_from_children(children: list[Token], chars_to_strip: int) -> None:
    remaining = chars_to_strip
    while children and remaining > 0:
        first = children[0]
        if first.type == "softbreak":
            children.pop(0)
            remaining -= 1
            continue
        if first.type != "text":
            break
        text = first.content or ""
        if len(text) <= remaining:
            remaining -= len(text)
            children.pop(0)
        else:
            first.content = text[remaining:]
            remaining = 0


def _rewrite_tasks_core(state: StateCore) -> None:
    tokens = state.tokens
    for index, token in enumerate(tokens):
        if token.type != "list_item_open":
            continue
        if (
            index + 2 < len(tokens)
            and tokens[index + 1].type == "paragraph_open"
            and tokens[index + 2].type == "inline"
        ):
            inline_token = tokens[index + 2]
            match = _TASK_RE.match(inline_token.content or "")
            if not match:
                continue
            checked = match.group(1).lower() == "x"
            token.attrJoin("class", "task-item")
            inline_token.content = inline_token.content[match.end() :]
            if inline_token.children:
                _strip_prefix_from_children(inline_token.children, match.end())
                badge = Token("offline_task_box", "span", 0)
                badge.meta = {"checked": checked}
                inline_token.children.insert(0, badge)


def _render_math_block(tokens: Any, idx: int, _options: Any, _env: Any) -> str:
    return (
        '<div class="offline-block offline-math">'
        '<div class="offline-block-label">LaTeX math (source)</div>'
        f'<pre><code class="language-latex">{_esc(tokens[idx].content)}</code></pre>'
        "</div>\n"
    )


def _render_math_inline(tokens: Any, idx: int, _options: Any, _env: Any) -> str:
    return f'<code class="offline-inline-math" title="LaTeX math">{_esc(tokens[idx].content)}</code>'


def _render_callout_title(tokens: Any, idx: int, _options: Any, _env: Any) -> str:
    return f'<div class="callout-title">{_esc(tokens[idx].content)}</div>\n'


def _render_task_box(tokens: Any, idx: int, _options: Any, _env: Any) -> str:
    checked = bool((tokens[idx].meta or {}).get("checked"))
    if checked:
        return '<span class="task-box task-box-checked" aria-label="Completed">&#9745;</span> '
    return '<span class="task-box" aria-label="Open">&#9744;</span> '


def _render_wikilink(tokens: Any, idx: int, _options: Any, env: Any) -> str:
    meta = tokens[idx].meta or {}
    source_space: KnowledgeSpace = env["source_space"]
    current_rel: str = env["current_rel"]
    html_paths: Mapping[PageTarget, str] = env["html_paths"]
    redirects: Mapping[PageTarget, PageTarget] = env["redirects"]
    parsed = parse_wikilink_parts(
        source_space,
        str(meta.get("raw_target") or ""),
        meta.get("raw_label"),
        raw=str(meta.get("raw") or ""),
    )
    if parsed is None:
        return _esc(str(meta.get("raw") or ""))
    resolved = resolve_redirect_target(
        source_space,
        (parsed.target_space, parsed.target_slug),
        redirects,
    )
    target_rel = html_paths.get(resolved)
    if target_rel is None:
        return (
            '<span class="wikilink wikilink-missing" title="Page not in this export">'
            f"{_esc(parsed.label)}</span>"
        )
    href = posixpath.relpath(target_rel, posixpath.dirname(current_rel))
    return f'<a class="wikilink" href="{_esc(href)}">{_esc(parsed.label)}</a>'


def _render_ua_component_fence(info: str, content: str) -> str | None:
    if not info.startswith("ua-"):
        return None
    kind = info[3:]
    if kind not in load_registry()["components"]:
        return None
    try:
        parsed = parse_component_yaml(kind, content)
        return render_component_html(kind, parsed, offline=True) + "\n"
    except (ComponentValidationError, YamlSubsetError):
        return None


def _make_fence_renderer(default_fence: Any) -> Any:
    def _render_fence(tokens: Any, idx: int, options: Any, env: Any) -> str:
        token = tokens[idx]
        parts = (token.info or "").split(None, 1)
        info = parts[0].lower() if parts else ""
        if info == "mermaid":
            return (
                '<div class="offline-block offline-mermaid">'
                '<div class="offline-block-label">Mermaid diagram (source)</div>'
                f'<pre><code class="language-mermaid">{_esc(token.content)}</code></pre>'
                "</div>\n"
            )
        rendered_component = _render_ua_component_fence(info, token.content)
        if rendered_component is not None:
            return rendered_component
        if default_fence is not None:
            return default_fence(tokens, idx, options, env)
        return f"<pre><code>{_esc(token.content)}</code></pre>\n"

    return _render_fence


def _protect_table_wikilinks_core(state: StateCore) -> None:
    if "[[" in state.src and "|" in state.src:
        layout = state.env.get("block_layout") if isinstance(state.env, dict) else None
        state.src = protect_table_wikilinks(state.src, layout=layout)


def _rewrite_table_alignment_core(state: StateCore) -> None:
    for token in state.tokens:
        if token.type not in {"th_open", "td_open"}:
            continue
        raw_style = str(token.attrGet("style") or "")
        if not raw_style:
            continue
        if token.attrs:
            token.attrs.pop("style", None)
        normalized = raw_style.replace(" ", "").lower().rstrip(";")
        align_class = _TABLE_ALIGN_CLASSES.get(normalized)
        if align_class:
            token.attrJoin("class", align_class)


def _validate_export_markdown_url(url: str) -> bool:
    """Allow safe export URLs plus data:image/ URLs during parsing so data images render as placeholders (C63)."""

    if is_safe_export_url(url):
        return True
    candidate = (url or "").strip()
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in candidate):
        return False
    return bool(_DATA_IMAGE_URL_RE.match(candidate))


def _strip_unsafe_links_in_children(children: list[Token]) -> list[Token]:
    cleaned: list[Token] = []
    link_stack: list[bool] = []
    for child in children:
        if child.type == "link_open":
            is_safe = is_safe_export_url(str(child.attrGet("href") or ""))
            link_stack.append(is_safe)
            if is_safe:
                cleaned.append(child)
        elif child.type == "link_close":
            if link_stack and link_stack.pop():
                cleaned.append(child)
        else:
            cleaned.append(child)
    return cleaned


def _strip_unsafe_links_core(state: StateCore) -> None:
    """Strip any link tokens whose href is not allowed by is_safe_export_url (keeps data: links out of <a>, C63)."""

    for token in state.tokens:
        if token.type == "inline" and token.children:
            token.children = _strip_unsafe_links_in_children(token.children)


def _mark_images_inside_links_core(state: StateCore) -> None:
    """Flag image tokens nested inside links in a single linear pass per inline token (C30)."""

    for token in state.tokens:
        if token.type != "inline" or not token.children:
            continue
        link_depth = 0
        for child in token.children:
            if child.type == "link_open":
                link_depth += 1
            elif child.type == "link_close" and link_depth > 0:
                link_depth -= 1
            elif child.type == "image" and link_depth > 0:
                child.meta["inside_link"] = True


def _make_image_renderer(md: MarkdownIt) -> Any:
    def _render_image(tokens: Any, idx: int, options: Any, env: Any) -> str:
        token = tokens[idx]
        src = str(token.attrGet("src") or "").strip()
        alt = md.renderer.renderInlineAsText(token.children or [], options, env).strip()
        label = f"Image: {alt}" if alt else "Image"
        if (token.meta or {}).get("inside_link"):
            return f'<span class="offline-image-inline">{_esc(label)}</span>'
        if is_safe_export_url(src):
            rel_attr = (
                ' rel="noopener noreferrer"'
                if _url_scheme(src) in _ALLOWED_URL_SCHEMES
                else ""
            )
            return f'<a class="offline-image-link" href="{_esc(src)}"{rel_attr}>{_esc(label)}</a>'
        return f'<span class="offline-image-blocked">{_esc(label)}</span>'

    return _render_image


def _make_link_open_renderer(md: MarkdownIt) -> Any:
    def _render_link_open(tokens: Any, idx: int, options: Any, env: Any) -> str:
        token = tokens[idx]
        href = str(token.attrGet("href") or "")
        if _url_scheme(href) in _ALLOWED_URL_SCHEMES:
            token.attrSet("rel", "noopener noreferrer")
        return md.renderer.renderToken(tokens, idx, options, env)

    return _render_link_open


def _footnote_ref_inline_rule(state: StateInline, silent: bool) -> bool:
    pos = state.pos
    if state.src[pos : pos + 2] != "[^":
        return False
    if has_odd_preceding_backslashes(state.src, pos):
        return False
    match = FOOTNOTE_REF_RE.match(state.src, pos)
    if match is None:
        return False
    after = pos + len(match.group(0))
    if after < state.posMax and state.src[after] == ":":
        return False
    if not silent:
        token = state.push("offline_footnote_ref", "sup", 0)
        token.content = match.group(1)
        token.meta = {"id": match.group(1)}
    state.pos = after
    return True


def _append_footnote_section(
    kept: list[Token],
    footnotes: list[tuple[str, Token | None]],
) -> None:
    kept.append(Token("offline_footnotes_open", "section", 1))
    for fn_id, inline_tok in footnotes:
        item_open = Token("offline_footnote_item_open", "li", 1)
        item_open.meta = {"id": fn_id}
        kept.append(item_open)
        if inline_tok is not None:
            kept.append(inline_tok)
        kept.append(Token("offline_footnote_item_close", "li", -1))
    kept.append(Token("offline_footnotes_close", "section", -1))


def _advance_past_footnote_close(tokens: list[Token], idx: int) -> int:
    idx += 1
    while idx < len(tokens) and tokens[idx].type != "footnote_def_close":
        idx += 1
    return idx + 1


def _collect_footnotes_core(state: StateCore) -> None:
    """Move ``[^id]: ...`` definitions into a bottom footnotes section (matches JS reader.mjs, C57, C63)."""

    kept: list[Token] = []
    footnotes: list[tuple[str, Token | None]] = []
    seen_ids: set[str] = set()
    tokens = state.tokens
    idx = 0
    while idx < len(tokens):
        tok = tokens[idx]
        if tok.type != "footnote_def_open":
            kept.append(tok)
            idx += 1
            continue
        fn_id = str((tok.meta or {}).get("id") or "1")
        if fn_id not in seen_ids:
            seen_ids.add(fn_id)
            next_tok = tokens[idx + 1] if idx + 1 < len(tokens) else None
            inline_tok = next_tok if next_tok is not None and next_tok.type == "inline" else None
            footnotes.append((fn_id, inline_tok))
        idx = _advance_past_footnote_close(tokens, idx)

    state.env["defined_footnotes"] = seen_ids
    if footnotes:
        _append_footnote_section(kept, footnotes)
        state.tokens = kept


def _render_footnote_ref(tokens: Any, idx: int, _options: Any, env: Any) -> str:
    fn_id = str((tokens[idx].meta or {}).get("id") or tokens[idx].content or "")
    safe_id = _esc(fn_id)
    defined = env.get("defined_footnotes") if isinstance(env, dict) else None
    if isinstance(defined, set) and fn_id in defined:
        return f'<sup class="footnote-ref"><a href="#fn-{safe_id}">[{safe_id}]</a></sup>'
    return f'<sup class="footnote-ref footnote-ref-missing">[{safe_id}]</sup>'


def _render_footnotes_open(_tokens: Any, _idx: int, _options: Any, _env: Any) -> str:
    return '<section class="offline-footnotes"><ul class="footnote-list">\n'


def _render_footnotes_close(_tokens: Any, _idx: int, _options: Any, _env: Any) -> str:
    return "</ul></section>\n"


def _render_footnote_item_open(tokens: Any, idx: int, _options: Any, _env: Any) -> str:
    fn_id = str((tokens[idx].meta or {}).get("id") or "1")
    safe_id = _esc(fn_id)
    return (
        f'<li class="footnote-item" id="fn-{safe_id}" data-footnote-def="{safe_id}">'
        f'<span class="footnote-label">[{safe_id}]</span> '
    )


def _render_footnote_item_close(_tokens: Any, _idx: int, _options: Any, _env: Any) -> str:
    return "</li>\n"


def _build_markdown_renderer() -> MarkdownIt:
    md = (
        MarkdownIt(
            "commonmark",
            {"html": False, "linkify": False, "maxNesting": MARKDOWN_MAX_NESTING},
        )
        .enable("table")
        .enable("strikethrough")
    )
    md.validateLink = _validate_export_markdown_url
    md.core.ruler.before("block", "ua_protect_table_wikilinks", _protect_table_wikilinks_core)
    md.block.ruler.before("fence", "offline_math_block", math_block_rule, {"alt": ["paragraph", "reference", "blockquote"]})
    md.block.ruler.before("reference", "footnote_def", footnote_def_rule, {"alt": ["paragraph", "reference", "blockquote"]})
    md.inline.ruler.before("link", "wikilink", _wikilink_inline_rule)
    md.inline.ruler.before("link", "offline_math_inline", _inline_math_rule)
    md.inline.ruler.before("link", "offline_footnote_ref", _footnote_ref_inline_rule)
    md.core.ruler.after("inline", "ua_callouts", _rewrite_callouts_core)
    md.core.ruler.after("ua_callouts", "ua_tasks", _rewrite_tasks_core)
    md.core.ruler.after("ua_tasks", "ua_table_align", _rewrite_table_alignment_core)
    md.core.ruler.after("ua_table_align", "ua_strip_unsafe_links", _strip_unsafe_links_core)
    md.core.ruler.after("ua_strip_unsafe_links", "ua_mark_linked_images", _mark_images_inside_links_core)
    md.core.ruler.after("ua_mark_linked_images", "ua_footnotes", _collect_footnotes_core)

    md.renderer.rules["fence"] = _make_fence_renderer(md.renderer.rules.get("fence"))
    md.renderer.rules["image"] = _make_image_renderer(md)
    md.renderer.rules["offline_math_block"] = _render_math_block
    md.renderer.rules["offline_math_inline"] = _render_math_inline
    md.renderer.rules["callout_title"] = _render_callout_title
    md.renderer.rules["offline_task_box"] = _render_task_box
    md.renderer.rules["wikilink"] = _render_wikilink
    md.renderer.rules["link_open"] = _make_link_open_renderer(md)
    md.renderer.rules["offline_footnote_ref"] = _render_footnote_ref
    md.renderer.rules["offline_footnotes_open"] = _render_footnotes_open
    md.renderer.rules["offline_footnotes_close"] = _render_footnotes_close
    md.renderer.rules["offline_footnote_item_open"] = _render_footnote_item_open
    md.renderer.rules["offline_footnote_item_close"] = _render_footnote_item_close
    precompile_markdown_parser(md)
    return md


_MD_RENDERER = _build_markdown_renderer()


def render_markdown_to_static_html(
    body: str,
    *,
    source_space: KnowledgeSpace,
    current_rel: str,
    html_paths: Mapping[PageTarget, str],
    redirects: Mapping[PageTarget, PageTarget],
    block_layout: MarkdownBlockLayout | None = None,
    strip_leading_front_matter: bool = True,
) -> str:
    """Render one knowledge page's Markdown body into safe offline HTML."""

    env: dict[str, Any] = {
        "source_space": source_space,
        "current_rel": current_rel,
        "html_paths": html_paths,
        "redirects": redirects,
    }
    if block_layout is not None:
        env["block_layout"] = block_layout
    source = strip_front_matter(body or "") if strip_leading_front_matter else (body or "")
    return _MD_RENDERER.render(source, env)


def _page_backlink_targets(
    page: ExportPage,
    stripped_body: str,
    page_layout: MarkdownBlockLayout | None,
) -> list[PageTarget]:
    """Return every backlink target referenced by ``page``, including leading front matter (C31)."""

    targets: list[PageTarget] = []
    parsed_fm = parse_front_matter(page.body)
    if parsed_fm.has_front_matter and "[[" in parsed_fm.raw_front_matter:
        targets.extend(link_targets(page.space, parsed_fm.raw_front_matter))
    targets.extend(
        (link.target_space, link.target_slug)
        for link in extract_wikilinks(page.space, stripped_body, layout=page_layout)
    )
    return targets


def _compute_backlinks(
    bundle: ExportBundle,
    html_paths: Mapping[PageTarget, str],
    layouts: Mapping[PageTarget, MarkdownBlockLayout] | None = None,
    *,
    stripped_bodies: Mapping[PageTarget, str] | None = None,
    cancel_event: threading.Event | None = None,
) -> dict[PageTarget, list[ExportPage]]:
    backlinks: dict[PageTarget, list[ExportPage]] = {}
    for page in bundle.pages:
        check_export_cancelled(cancel_event)
        source_key = (page.space, page.slug)
        seen_targets: set[PageTarget] = set()
        page_layout = layouts.get(source_key) if layouts is not None else None
        page_body = (
            stripped_bodies[source_key]
            if stripped_bodies is not None and source_key in stripped_bodies
            else strip_front_matter(page.body)
        )
        for target in _page_backlink_targets(page, page_body, page_layout):
            resolved = resolve_redirect_target(
                page.space,
                target,
                bundle.redirects,
            )
            if resolved == source_key or resolved in seen_targets or resolved not in html_paths:
                continue
            seen_targets.add(resolved)
            backlinks.setdefault(resolved, []).append(page)
    for items in backlinks.values():
        items.sort(key=lambda item: (item.space.value, item.title.lower(), item.slug))
    return backlinks


def _render_manifest_banner(bundle: ExportBundle) -> str:
    parts = [
        f"Team <strong>{_esc(bundle.team_id)}</strong>",
        f"Scope <strong>{_esc(bundle.space.value)}</strong>",
        f"Pages <strong>{len(bundle.pages)}</strong>",
        f"Exported <strong>{_esc(bundle.exported_at_utc)}</strong>",
    ]
    banner = f'<p class="export-meta">{" &middot; ".join(parts)}</p>'
    if bundle.truncated:
        limit_text = str(bundle.page_limit) if bundle.page_limit is not None else str(len(bundle.pages))
        total_hint = (
            f" of {bundle.total_available_pages}"
            if bundle.total_available_pages is not None
            else ""
        )
        banner += (
            '<div class="truncation-notice" role="status">'
            f"This export was cut short at the {limit_text}-page limit "
            f"({len(bundle.pages)}{total_hint} pages included). "
            "Use the offline CLI exporter (<code>assistant_cli knowledge export</code>) for a complete archive."
            "</div>"
        )
    if bundle.incomplete:
        failed_hint = (
            f" ({bundle.failed_reads} page(s) could not be read)"
            if bundle.failed_reads > 0
            else ""
        )
        banner += (
            '<div class="truncation-notice" role="status">'
            f"The page list changed while this export was collected{failed_hint}, so some pages may be missing or out of date. "
            "Run the export again or use the offline CLI exporter (<code>assistant_cli knowledge export</code>) "
            "for a consistent snapshot."
            "</div>"
        )
    if bundle.include_notes and bundle.notes_per_page_limit is not None:
        banner += (
            '<p class="export-meta">'
            f"Includes up to the {bundle.notes_per_page_limit} newest open notes per page "
            "(the offline CLI export includes all)."
            "</p>"
        )
    return banner


def _render_index_html(bundle: ExportBundle, html_paths: Mapping[PageTarget, str]) -> str:
    items_html: list[str] = []
    for page in bundle.pages:
        rel = html_paths[(page.space, page.slug)]
        tags_html = "".join(f'<span class="tag">{_esc(tag)}</span>' for tag in page.tags)
        search_blob = " ".join(
            [page.title, page.slug, page.summary, page.page_type, " ".join(page.tags)]
        ).lower()
        archived_badge = (
            '<span class="badge badge-archived">archived</span>'
            if page.status is PageStatus.ARCHIVED
            else ""
        )
        summary_html = f'<p class="card-summary">{_esc(page.summary)}</p>' if page.summary else ""
        items_html.append(
            "<li class=\"page-item\" "
            f'data-space="{_esc(page.space.value)}" '
            f'data-status="{_esc(page.status.value)}" '
            f'data-type="{_esc(page.page_type)}" '
            f'data-search="{_esc(search_blob)}">'
            f'<div class="card-head">'
            f'<a class="card-title" href="{_esc(rel)}">{_esc(page.title)}</a>'
            f'<span class="badge">{_esc(page.space.value)}</span>'
            f'<span class="badge badge-muted">{_esc(page.page_type)}</span>'
            f"{archived_badge}"
            "</div>"
            f"{summary_html}"
            f'<div class="card-foot"><span>Rev {page.revision} &middot; {_esc(page.updated_at_utc)} &middot; {_esc(page.updated_by)}</span>'
            f'<span class="tags">{tags_html}</span></div>'
            "</li>"
        )

    list_content = "\n".join(items_html) or '<li class="empty-state">No pages in this export.</li>'
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="{_INDEX_CSP}">
<title>Knowledge Export &mdash; {_esc(bundle.team_id)}</title>
<link rel="stylesheet" href="assets/wiki.css">
<script src="assets/wiki.js" defer></script>
</head>
<body>
<main class="shell">
  <header class="index-header">
    <h1>Knowledge Base Export</h1>
    {_render_manifest_banner(bundle)}
  </header>
  <section class="controls" aria-label="Filter pages">
    <input id="wiki-search" type="search" placeholder="Filter by title, slug, tag, or summary..." autocomplete="off">
    <div class="filter-group" role="group" aria-label="Space filter">
      <button type="button" class="filter-btn is-active" data-filter-space="all">All spaces</button>
      <button type="button" class="filter-btn" data-filter-space="team">Team</button>
      <button type="button" class="filter-btn" data-filter-space="personal">Personal</button>
    </div>
    <span id="wiki-count" class="result-count">{len(bundle.pages)} pages</span>
  </section>
  <ul id="wiki-list" class="page-list">
{list_content}
  </ul>
</main>
</body>
</html>
"""


def _render_page_html(
    bundle: ExportBundle,
    page: ExportPage,
    *,
    current_rel: str,
    html_paths: Mapping[PageTarget, str],
    backlinks: list[ExportPage],
    block_layout: MarkdownBlockLayout | None = None,
    stripped_body: str | None = None,
) -> str:
    current_dir = posixpath.dirname(current_rel)
    index_href = posixpath.relpath("index.html", current_dir)
    css_href = posixpath.relpath("assets/wiki.css", current_dir)
    rendered_body = render_markdown_to_static_html(
        stripped_body if stripped_body is not None else page.body,
        source_space=page.space,
        current_rel=current_rel,
        html_paths=html_paths,
        redirects=bundle.redirects,
        block_layout=block_layout,
        strip_leading_front_matter=stripped_body is None,
    )
    tags_html = "".join(f'<span class="tag">{_esc(tag)}</span>' for tag in page.tags)
    archived_banner = (
        '<div class="archived-banner">This page is archived.</div>'
        if page.status is PageStatus.ARCHIVED
        else ""
    )
    summary_html = f'<p class="page-summary">{_esc(page.summary)}</p>' if page.summary else ""

    backlinks_html = ""
    if backlinks:
        links = "".join(
            f'<li><a href="{_esc(posixpath.relpath(html_paths[(src.space, src.slug)], current_dir))}">'
            f"{_esc(src.title)}</a> "
            f'<span class="badge badge-muted">{_esc(src.space.value)}</span></li>'
            for src in backlinks
        )
        backlinks_html = f'<section class="page-section"><h2>Linked from</h2><ul class="backlinks">{links}</ul></section>'

    notes_html = ""
    if bundle.include_notes and page.notes:
        note_items = "".join(
            f'<li><div class="note-meta"><strong>{_esc(note.author)}</strong> '
            f"&middot; {_esc(note.created_at_utc)}</div>"
            f'<p class="note-body">{_esc(note.body)}</p></li>'
            for note in page.notes
        )
        notes_html = f'<section class="page-section"><h2>Open notes</h2><ul class="notes-list">{note_items}</ul></section>'

    history_html = ""
    if bundle.include_history and page.revisions:
        rev_items = "".join(
            f'<li><strong>Rev {rev.revision}</strong> ({_esc(rev.change_kind)}) &middot; '
            f"{_esc(rev.author)} &middot; {_esc(rev.created_at_utc)}"
            + (f" &mdash; {_esc(rev.change_summary)}" if rev.change_summary else "")
            + "</li>"
            for rev in reversed(page.revisions)
        )
        history_html = (
            f'<section class="page-section"><h2>Revision history</h2>'
            f'<ul class="history-list">{rev_items}</ul></section>'
        )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="{_PAGE_CSP}">
<title>{_esc(page.title)} &mdash; Knowledge Export</title>
<link rel="stylesheet" href="{_esc(css_href)}">
</head>
<body>
<main class="shell article-shell">
  <nav class="breadcrumb"><a href="{_esc(index_href)}">&larr; All pages</a></nav>
  <article class="article">
    <header class="article-header">
      <div class="article-badges">
        <span class="badge">{_esc(page.space.value)}</span>
        <span class="badge badge-muted">{_esc(page.page_type)}</span>
        <span class="badge badge-muted">rev {page.revision}</span>
      </div>
      <h1>{_esc(page.title)}</h1>
      {archived_banner}
      {summary_html}
      <p class="article-meta">Updated {_esc(page.updated_at_utc)} by {_esc(page.updated_by)} &middot; Slug <code>{_esc(page.slug)}</code></p>
      <div class="tags">{tags_html}</div>
    </header>
    <div class="article-body">
{rendered_body}
    </div>
    {backlinks_html}
    {notes_html}
    {history_html}
  </article>
</main>
</body>
</html>
"""


_STATIC_WIKI_CSS = """\
:root {
  color-scheme: light dark;
  --bg: #faf9f6;
  --surface: #ffffff;
  --text: #1f1f1c;
  --muted: #5d5c56;
  --border: #e5e2d9;
  --accent: #2557a7;
  --missing: #b42318;
  --code-bg: #f3f1eb;
  --callout-bg: #f4f6fa;
}
@media (prefers-color-scheme: dark) {
  :root {
    --bg: #161614;
    --surface: #1e1e1b;
    --text: #ecebe4;
    --muted: #a1a098;
    --border: #31312b;
    --accent: #7aa7ff;
    --missing: #f97066;
    --code-bg: #252521;
    --callout-bg: #1d2433;
  }
}
* { box-sizing: border-box; }
body {
  margin: 0;
  background: var(--bg);
  color: var(--text);
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
  line-height: 1.65;
}
.shell {
  max-width: 820px;
  margin: 0 auto;
  padding: 2.5rem 1.5rem 4rem;
}
a { color: var(--accent); text-decoration: none; }
a:hover { text-decoration: underline; }
.export-meta, .article-meta, .result-count, .note-meta {
  color: var(--muted);
  font-size: 0.9rem;
}
.truncation-notice, .archived-banner {
  margin: 1rem 0;
  padding: 0.75rem 1rem;
  border: 1px solid var(--border);
  border-left: 4px solid #b54708;
  background: var(--surface);
  border-radius: 6px;
}
.controls {
  display: flex;
  flex-wrap: wrap;
  gap: 0.75rem;
  align-items: center;
  margin: 1.5rem 0;
}
#wiki-search {
  flex: 1 1 240px;
  padding: 0.55rem 0.75rem;
  border: 1px solid var(--border);
  border-radius: 6px;
  background: var(--surface);
  color: var(--text);
  font-size: 0.95rem;
}
.filter-group { display: flex; gap: 0.35rem; }
.filter-btn {
  padding: 0.45rem 0.75rem;
  border: 1px solid var(--border);
  border-radius: 6px;
  background: var(--surface);
  color: var(--text);
  cursor: pointer;
}
.filter-btn.is-active {
  border-color: var(--accent);
  color: var(--accent);
  font-weight: 600;
}
.page-list { list-style: none; padding: 0; margin: 0; display: grid; gap: 0.75rem; }
.page-item {
  padding: 1rem 1.15rem;
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 8px;
}
.page-item[hidden] { display: none; }
.card-head { display: flex; flex-wrap: wrap; gap: 0.5rem; align-items: center; }
.card-title { font-weight: 600; font-size: 1.05rem; }
.card-summary, .page-summary { margin: 0.4rem 0 0.6rem; color: var(--muted); }
.card-foot { display: flex; flex-wrap: wrap; justify-content: space-between; gap: 0.5rem; font-size: 0.85rem; color: var(--muted); }
.badge, .tag {
  display: inline-block;
  padding: 0.12rem 0.5rem;
  border-radius: 999px;
  font-size: 0.78rem;
  border: 1px solid var(--border);
}
.badge-muted { color: var(--muted); }
.badge-archived { color: #b54708; }
.tags { display: flex; flex-wrap: wrap; gap: 0.35rem; }
.breadcrumb { margin-bottom: 1.25rem; font-size: 0.9rem; }
.article-header h1 { margin: 0.35rem 0 0.5rem; font-size: 2rem; line-height: 1.25; }
.article-body { margin-top: 1.75rem; }
.article-body pre {
  padding: 0.9rem 1rem;
  background: var(--code-bg);
  border-radius: 6px;
  overflow-x: auto;
}
.article-body code {
  font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  font-size: 0.9em;
  background: var(--code-bg);
  padding: 0.1rem 0.3rem;
  border-radius: 4px;
}
.article-body pre code { background: none; padding: 0; }
.article-body table { width: 100%; border-collapse: collapse; margin: 1.25rem 0; }
.article-body th, .article-body td {
  border: 1px solid var(--border);
  padding: 0.5rem 0.7rem;
  text-align: left;
}
.article-body th.align-left, .article-body td.align-left { text-align: left; }
.article-body th.align-center, .article-body td.align-center { text-align: center; }
.article-body th.align-right, .article-body td.align-right { text-align: right; }
.article-body blockquote {
  margin: 1rem 0;
  padding: 0.75rem 1rem;
  border-left: 3px solid var(--border);
  background: var(--callout-bg);
  border-radius: 0 6px 6px 0;
}
.callout-title { font-weight: 700; margin-bottom: 0.35rem; }
.callout-warning, .callout-caution { border-left-color: #b54708; }
.callout-tip { border-left-color: #16794f; }
.callout-note, .callout-important { border-left-color: var(--accent); }
.wikilink-missing { color: var(--missing); border-bottom: 1px dashed var(--missing); }
.offline-block {
  margin: 1rem 0;
  border: 1px solid var(--border);
  border-radius: 6px;
  overflow: hidden;
}
.offline-block-label {
  padding: 0.35rem 0.75rem;
  font-size: 0.8rem;
  font-weight: 600;
  color: var(--muted);
  background: var(--surface);
  border-bottom: 1px solid var(--border);
}
.offline-block pre { margin: 0; border-radius: 0; }
.task-item { list-style: none; }
.footnote-ref { font-size: 0.78em; margin-left: 0.1rem; }
.footnote-ref-missing { color: var(--muted); }
.offline-footnotes {
  margin-top: 2rem;
  padding-top: 1rem;
  border-top: 1px solid var(--border);
  font-size: 0.92rem;
}
.footnote-list { list-style: none; padding-left: 0; margin: 0; display: grid; gap: 0.45rem; }
.footnote-item { color: var(--text); }
.footnote-label { font-weight: 600; color: var(--muted); margin-right: 0.25rem; }
.page-section { margin-top: 2rem; padding-top: 1.25rem; border-top: 1px solid var(--border); }
[data-vl-component] { margin: 1.25rem 0; }
[data-vl-component="callout"] {
  padding: 0.85rem 1rem;
  border: 1px solid var(--border);
  border-left: 4px solid var(--accent);
  border-radius: 6px;
  background: var(--callout-bg);
}
[data-vl-component="callout"][data-vl-tone="warning"] { border-left-color: #b54708; }
[data-vl-component="callout"][data-vl-tone="caution"] { border-left-color: var(--missing); }
[data-vl-component="callout"][data-vl-tone="tip"] { border-left-color: #16794f; }
[data-vl-part="title"] { font-weight: 700; margin: 0 0 0.35rem; }
[data-vl-part="body"], [data-vl-part="text"] { margin: 0.25rem 0 0; }
[data-vl-component="infobox"] {
  border: 1px solid var(--border);
  border-radius: 8px;
  padding: 0.85rem 1rem;
  background: var(--surface);
}
[data-vl-component="infobox"] [data-vl-part="rows"] {
  display: grid;
  grid-template-columns: minmax(90px, 160px) 1fr;
  gap: 0.35rem 0.75rem;
  margin: 0.5rem 0 0;
}
[data-vl-component="infobox"] [data-vl-part="label"] { font-weight: 600; color: var(--muted); }
[data-vl-component="infobox"] [data-vl-part="value"] { margin: 0; }
[data-vl-component="infobox"] [data-vl-part="value"][data-vl-status]::before {
  content: "";
  display: inline-block;
  width: 0.5rem;
  height: 0.5rem;
  border-radius: 50%;
  margin-right: 0.4rem;
  vertical-align: middle;
  background: #16794f;
}
[data-vl-component="infobox"] [data-vl-part="value"][data-vl-status="draft"]::before { background: var(--accent); }
[data-vl-component="infobox"] [data-vl-part="value"][data-vl-status="warning"]::before { background: #b54708; }
[data-vl-component="infobox"] [data-vl-part="value"][data-vl-status="archived"]::before { background: var(--muted); }
[data-vl-part="status"] {
  display: inline-block;
  margin-left: 0.4rem;
  padding: 0.05rem 0.45rem;
  border-radius: 999px;
  border: 1px solid var(--border);
  font-size: 0.75rem;
  color: var(--muted);
  vertical-align: middle;
}
[data-vl-component="figure"] {
  border: 1px solid var(--border);
  border-radius: 8px;
  padding: 0.85rem 1rem;
  background: var(--surface);
}
[data-vl-part="placeholder"] { font-style: italic; color: var(--muted); margin: 0; }
[data-vl-component="figure"] [data-vl-part="caption"] { margin-top: 0.5rem; font-size: 0.9rem; color: var(--muted); }
[data-vl-component="pullquote"] {
  border-left: 4px solid var(--accent);
  padding: 0.65rem 1rem;
  background: var(--surface);
}
[data-vl-component="pullquote"] [data-vl-part="quote"] { margin: 0; font-size: 1.08rem; font-style: italic; }
[data-vl-component="pullquote"] [data-vl-part="attribution"] { margin-top: 0.45rem; font-size: 0.88rem; color: var(--muted); }
[data-vl-component="stats"], [data-vl-component="cards"] {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(160px, 1fr));
  gap: 0.75rem;
}
[data-vl-component="stats"][data-vl-cols="2"], [data-vl-component="cards"][data-vl-cols="2"] {
  grid-template-columns: repeat(2, minmax(0, 1fr));
}
[data-vl-component="stats"][data-vl-cols="3"], [data-vl-component="cards"][data-vl-cols="3"] {
  grid-template-columns: repeat(3, minmax(0, 1fr));
}
[data-vl-component="stats"][data-vl-cols="4"], [data-vl-component="cards"][data-vl-cols="4"] {
  grid-template-columns: repeat(4, minmax(0, 1fr));
}
[data-vl-component="stats"] [data-vl-part="item"], [data-vl-component="cards"] [data-vl-part="card"] {
  border: 1px solid var(--border);
  border-radius: 8px;
  padding: 0.75rem 0.9rem;
  background: var(--surface);
  display: grid;
  gap: 0.25rem;
}
[data-vl-component="stats"] [data-vl-part="value"] { font-size: 1.4rem; font-weight: 700; }
[data-vl-component="stats"] [data-vl-part="detail"] { font-size: 0.85rem; color: var(--accent); }
[data-vl-component="stats"] [data-vl-part="item"][data-vl-trend="up"] [data-vl-part="detail"]::before { content: "▲ "; }
[data-vl-component="stats"] [data-vl-part="item"][data-vl-trend="down"] [data-vl-part="detail"]::before { content: "▼ "; }
[data-vl-component="cards"] [data-vl-part="eyebrow"] {
  font-size: 0.75rem;
  font-weight: 600;
  text-transform: uppercase;
  color: var(--accent);
}
[data-vl-part="label"], [data-vl-part="note"], [data-vl-part="date"] {
  font-size: 0.85rem;
  color: var(--muted);
}
[data-vl-component="steps"] [data-vl-part="list"],
[data-vl-component="timeline"] [data-vl-part="list"],
[data-vl-component="checklist"] [data-vl-part="list"] {
  margin: 0.5rem 0 0;
  padding-left: 1.25rem;
  display: grid;
  gap: 0.5rem;
}
[data-vl-component="timeline"] [data-vl-part="list"] {
  list-style: none;
  padding-left: 0.85rem;
  border-left: 2px solid var(--border);
}
[data-vl-component="timeline"] [data-vl-part="entry"][data-vl-status="done"] [data-vl-part="status"],
[data-vl-component="timeline"] [data-vl-part="entry"][data-vl-status="current"] [data-vl-part="status"] {
  border-color: var(--accent);
  color: var(--accent);
}
[data-vl-component="timeline"] [data-vl-part="entry-title"],
[data-vl-component="steps"] [data-vl-part="step-title"] { display: block; }
[data-vl-component="timeline"] [data-vl-part="entry-body"],
[data-vl-component="steps"] [data-vl-part="step-body"],
[data-vl-component="steps"] [data-vl-part="step-detail"] { margin: 0.25rem 0 0; }
[data-vl-component="checklist"] [data-vl-part="list"] { list-style: none; padding-left: 0; }
[data-vl-component="checklist"] [data-vl-part="item"] {
  display: flex;
  flex-wrap: wrap;
  align-items: baseline;
  gap: 0.35rem 0.5rem;
}
[data-vl-component="checklist"] [data-vl-part="box"] {
  position: relative;
  display: inline-grid;
  place-items: center;
  min-width: 1.2rem;
  font-weight: 700;
  color: var(--muted);
}
[data-vl-component="checklist"] [data-vl-part="item"][data-vl-checked="true"] [data-vl-part="box"] {
  color: var(--accent);
}
[data-vl-component="checklist"] [data-vl-part="item"][data-vl-checked="true"] [data-vl-part="text"] {
  color: var(--muted);
  text-decoration: line-through;
}
[data-vl-component="checklist"] [data-vl-part="state"],
[data-vl-component="checklist"] [data-vl-part="note-sep"] {
  position: absolute;
  width: 1px;
  height: 1px;
  padding: 0;
  margin: -1px;
  overflow: hidden;
  clip-path: inset(50%);
  white-space: nowrap;
  border: 0;
}
[data-vl-component="checklist"] [data-vl-part="note"] { flex-basis: 100%; margin-left: 1.7rem; }
[data-vl-component="comparison"] { overflow-x: auto; }
"""

_STATIC_WIKI_JS = """\
(function () {
  "use strict";
  var search = document.getElementById("wiki-search");
  var list = document.getElementById("wiki-list");
  var countEl = document.getElementById("wiki-count");
  var buttons = Array.prototype.slice.call(document.querySelectorAll("[data-filter-space]"));
  if (!list) return;
  var items = Array.prototype.slice.call(list.querySelectorAll(".page-item"));
  var activeSpace = "all";

  function applyFilter() {
    var query = search ? search.value.trim().toLowerCase() : "";
    var visible = 0;
    items.forEach(function (item) {
      var space = item.getAttribute("data-space") || "";
      var haystack = item.getAttribute("data-search") || "";
      var spaceOk = activeSpace === "all" || space === activeSpace;
      var queryOk = !query || haystack.indexOf(query) !== -1;
      var show = spaceOk && queryOk;
      item.hidden = !show;
      if (show) visible += 1;
    });
    if (countEl) {
      countEl.textContent = visible + (visible === 1 ? " page" : " pages");
    }
  }

  if (search) {
    search.addEventListener("input", applyFilter);
  }
  buttons.forEach(function (button) {
    button.addEventListener("click", function () {
      activeSpace = button.getAttribute("data-filter-space") || "all";
      buttons.forEach(function (other) {
        other.classList.toggle("is-active", other === button);
      });
      applyFilter();
    });
  });
})();
"""


def _wrap_page_render_error(page: ExportPage, exc: Exception) -> KnowledgeExportError:
    return wrap_page_render_error(
        f"{page.space.value}/{page.slug}",
        exc,
        logger=logger,
        event="knowledge_export_html_render_failed",
    )


def render_static_html_files(
    bundle: ExportBundle,
    *,
    manifest_bytes: bytes,
    on_file_bytes: Callable[[int], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> dict[str, bytes]:
    """Build the complete static HTML wiki file map (relative POSIX path -> UTF-8 bytes)."""

    check_export_cancelled(cancel_event)
    html_paths: dict[PageTarget, str] = {
        (page.space, page.slug): html_page_relpath(page) for page in bundle.pages
    }
    # Strip leading YAML front matter once per page so block classification, backlink
    # extraction, and static HTML rendering all operate on the same line coordinates.
    stripped_bodies: dict[PageTarget, str] = {}
    block_layouts: dict[PageTarget, MarkdownBlockLayout] = {}
    for page in bundle.pages:
        check_export_cancelled(cancel_event)
        key = (page.space, page.slug)
        stripped = strip_front_matter(page.body)
        stripped_bodies[key] = stripped
        if "[[" not in stripped:
            continue
        try:
            block_layouts[key] = classify_markdown_blocks(stripped)
        except KnowledgeExportError:
            raise
        except Exception as exc:
            raise _wrap_page_render_error(page, exc) from exc
    backlinks = _compute_backlinks(
        bundle,
        html_paths,
        block_layouts,
        stripped_bodies=stripped_bodies,
        cancel_event=cancel_event,
    )

    files: dict[str, bytes] = {}

    def _add(relpath: str, payload: bytes) -> None:
        check_export_cancelled(cancel_event)
        if on_file_bytes is not None:
            on_file_bytes(len(payload))
        files[relpath] = payload

    _add("index.html", _render_index_html(bundle, html_paths).encode("utf-8"))
    _add("manifest.json", manifest_bytes)
    _add("assets/wiki.css", _STATIC_WIKI_CSS.encode("utf-8"))
    _add("assets/wiki.js", _STATIC_WIKI_JS.encode("utf-8"))
    for page in bundle.pages:
        check_export_cancelled(cancel_event)
        key = (page.space, page.slug)
        rel = html_paths[key]
        try:
            page_html = _render_page_html(
                bundle,
                page,
                current_rel=rel,
                html_paths=html_paths,
                backlinks=backlinks.get(key, []),
                block_layout=block_layouts.get(key),
                stripped_body=stripped_bodies[key],
            )
        except KnowledgeExportError:
            raise
        except Exception as exc:
            raise _wrap_page_render_error(page, exc) from exc
        _add(rel, page_html.encode("utf-8"))
    return files
