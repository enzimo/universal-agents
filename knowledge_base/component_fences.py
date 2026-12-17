"""Write-path validation for ``ua-<component>`` visual-language fenced blocks (C47).

Extracts fenced code blocks using the shared ``knowledge_base.export_links``
CommonMark block parser (after stripping leading YAML front matter) and validates
any added or changed ``ua-*`` block with ``visual_language.components`` so invalid
fields, bad YAML, or unknown component names are refused with a plain message
instead of silently saving as raw code.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence

from knowledge_base.export_links import _BLOCK_PARSER
from visual_language import (
    ComponentValidationError,
    YamlSubsetError,
    parse_component_yaml,
    render_component_html,
    strip_front_matter,
)


def extract_ua_component_fences(body: str) -> tuple[tuple[str, str], ...]:
    """Return ``(lang_lower, content)`` pairs for every ``ua-*`` Markdown fence in ``body``."""
    stripped = strip_front_matter(body or "")
    if "ua-" not in stripped.lower():
        return ()
    tokens = _BLOCK_PARSER.parse(stripped)
    fences: list[tuple[str, str]] = []
    for tok in tokens:
        if tok.type != "fence":
            continue
        parts = (tok.info or "").split(None, 1)
        lang = parts[0].lower() if parts else ""
        if not lang.startswith("ua-"):
            continue
        content = tok.content[:-1] if tok.content.endswith("\n") else tok.content
        fences.append((lang, content))
    return tuple(fences)


def _format_fence_error(lang: str, kind: str, exc: Exception) -> str:
    detail = str(exc).strip()
    kind_prefix = f"Invalid {kind} block:"
    lang_prefix = f"Invalid {lang} block:"
    if detail.startswith(lang_prefix):
        return detail
    if kind and detail.startswith(kind_prefix):
        return f"{lang_prefix}{detail[len(kind_prefix):]}"
    return f"{lang_prefix} {detail}" if detail else f"{lang_prefix} check the YAML fields."


def validate_ua_component_fences(
    body: str,
    *,
    existing_bodies: Sequence[str] = (),
) -> None:
    """Validate every ``ua-*`` fence in ``body`` that was added or changed vs ``existing_bodies``.

    Unchanged fences already stored on a base revision are skipped (following C07)
    so older pages remain editable when changing unrelated text.
    """
    candidate_fences = extract_ua_component_fences(body)
    if not candidate_fences:
        return
    existing_counts: Counter[tuple[str, str]] = Counter()
    for prior_body in existing_bodies:
        if prior_body:
            existing_counts.update(extract_ua_component_fences(prior_body))
    for lang, content in candidate_fences:
        key = (lang, content)
        if existing_counts[key] > 0:
            existing_counts[key] -= 1
            continue
        kind = lang[3:]
        try:
            validated = parse_component_yaml(kind, content)
            render_component_html(kind, validated)
        except (ComponentValidationError, YamlSubsetError) as exc:
            raise ComponentValidationError(_format_fence_error(lang, kind, exc)) from exc
