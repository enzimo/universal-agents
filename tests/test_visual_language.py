"""Tests for the shared visual language registry, CSS, fonts, covers, and components."""

from __future__ import annotations

import json
from pathlib import Path
import re

import pytest

from visual_language import (
    ComponentValidationError,
    is_safe_image_src,
    is_safe_link_href,
    load_registry,
    parse_component_yaml,
    render_component_html,
    render_cover_svg,
    validate_component,
)
from visual_language.components import _mulberry32

REPO_ROOT = Path(__file__).resolve().parents[1]
VL_DIR = REPO_ROOT / "visual_language"
COMPONENTS_FIXTURE = VL_DIR / "fixtures" / "components.json"
COVERS_FIXTURE = VL_DIR / "fixtures" / "covers.json"


def _load_component_fixtures() -> dict:
    return json.loads(COMPONENTS_FIXTURE.read_text(encoding="utf-8"))


def _load_cover_fixtures() -> dict:
    return json.loads(COVERS_FIXTURE.read_text(encoding="utf-8"))


def _parse_css_declarations(block_body: str) -> dict[str, str]:
    decls: dict[str, str] = {}
    for raw in block_body.split(";"):
        entry = raw.strip()
        if not entry or ":" not in entry:
            continue
        prop, value = entry.split(":", 1)
        prop_clean = prop.strip()
        if prop_clean.startswith("--"):
            decls[prop_clean] = " ".join(value.split())
    return decls


def _extract_css_block(css: str, selector_substring: str) -> dict[str, str]:
    idx = css.find(selector_substring)
    assert idx != -1, f"Selector not found in visual_language.css: {selector_substring}"
    brace_open = css.find("{", idx)
    assert brace_open != -1
    brace_close = css.find("}", brace_open)
    assert brace_close != -1
    return _parse_css_declarations(css[brace_open + 1 : brace_close])


def test_registry_completeness_and_cross_references() -> None:
    registry = load_registry()
    assert len(registry["styles"]) == 11
    assert len(registry["accents"]) == 13
    assert len(registry["covers"]) == 7
    assert len(registry["types"]) == 7
    assert len(registry["layouts"]) == 3
    assert len(registry["components"]) == 10

    for style_id, style in registry["styles"].items():
        assert style["accent"] in registry["accents"], style_id
        assert style["cover"] in registry["covers"], style_id
        assert style["card_cover"] in registry["covers"], style_id
        assert style["type"] in registry["types"], style_id
        assert style["layout"] in registry["layouts"], style_id
        assert len(style["light"]) == 2
        assert len(style["dark"]) == 2

    # C22: Figure description documents the practical knowledge-page body limit.
    fig_desc = registry["components"]["figure"]["description"]
    assert "page body limit" in fig_desc.lower()


def test_bundled_fonts_licenses_and_stylesheet_have_no_external_urls() -> None:
    registry = load_registry()
    fonts_dir = VL_DIR / "fonts"
    licenses = (fonts_dir / "LICENSES.txt").read_text(encoding="utf-8")
    css = (VL_DIR / "visual_language.css").read_text(encoding="utf-8")

    # Zero external URLs in stylesheet (only local ./fonts/*.woff2).
    assert not re.search(r"url\(\s*['\"]?\s*(?:https?:|//)", css, re.IGNORECASE)
    for font in registry["fonts"]:
        font_path = fonts_dir / font["file"]
        assert font_path.is_file(), f"Missing bundled font file: {font_path}"
        assert font_path.stat().st_size > 1000
        assert f'./fonts/{font["file"]}' in css

    for family in (
        "Inter",
        "Fraunces",
        "Newsreader",
        "JetBrains Mono",
        "Instrument Serif",
        "Space Grotesk",
    ):
        assert family.lower().replace(" ", "-") in licenses.lower()

    for type_id in registry["types"]:
        assert f'[data-vl-type="{type_id}"]' in css
    for layout_id in registry["layouts"]:
        assert f'[data-vl-layout="{layout_id}"]' in css
    for comp_id in registry["components"]:
        assert f'[data-vl-component="{comp_id}"]' in css
    assert '[data-vl-contrast="high"]' in css
    assert "@media (prefers-contrast: more)" in css
    assert "@media (prefers-color-scheme: dark)" in css


def test_stylesheet_colors_swatches_dark_parity_and_site_mapping() -> None:
    """Verify CSS tokens match registry.json and site/system dark rules stay in sync (C17, C21)."""
    registry = load_registry()
    css = (VL_DIR / "visual_language.css").read_text(encoding="utf-8")

    # C17: Generated site mapping beats :root[data-color-mode="dark"] and maps warn/verify tokens.
    site_map = _extract_css_block(css, 'html:root[data-color-mode="dark"][data-vl-style] {')
    assert "--warn" in site_map
    assert "--warn-bg" in site_map
    assert "--verify-bg" in site_map

    site_common = _extract_css_block(css, "html:root[data-vl-style],")
    for token in (
        "--paper",
        "--panel",
        "--panel-soft",
        "--panel-strong",
        "--ink",
        "--muted",
        "--line",
        "--accent",
        "--accent-strong",
        "--accent-mid",
        "--warn",
        "--warn-bg",
        "--verify-bg",
    ):
        assert token in site_common, f"Missing site mapping token: {token}"

    # C17: Zero-specificity fallback derives component tokens from host page variables.
    fallback = _extract_css_block(css, ":where(:root) {")
    assert "--panel" in fallback["--vl-surface"]
    assert "--ink" in fallback["--vl-ink"]
    assert "--line" in fallback["--vl-rule"]
    assert "--accent" in fallback["--vl-acc"]

    # C26: Every --vl-* token in the :where(:root) fallback MUST be defined in the
    # base [data-vl-style] rule without referencing host site variables, or designed
    # sites would form a CSS custom-property cycle with html:root[data-vl-style].
    base_style = _extract_css_block(css, "\n[data-vl-style] {")
    fallback_vl_tokens = {key for key in fallback if key.startswith("--vl-")}
    missing_in_base = sorted(fallback_vl_tokens - set(base_style))
    assert not missing_in_base, f"Fallback tokens missing from [data-vl-style]: {missing_in_base}"
    site_mapped_tokens = set(site_common)
    for token_name, token_val in base_style.items():
        if not token_name.startswith("--vl-"):
            continue
        referenced = set(re.findall(r"var\(\s*(--[a-z0-9-]+)", token_val))
        overlap = sorted(referenced & site_mapped_tokens)
        assert not overlap, f"[data-vl-style] {token_name} creates a cycle via {overlap}"

    # Base [data-vl-style] defaults must not carry :root[data-vl-style] (would out-weigh
    # [data-vl-style="<name>"] on <html> in light mode).
    assert "[data-vl-style],\n:root[data-vl-style]" not in css

    # C21: Accent hex and on_accent match registry.json exactly.
    for accent_id, accent_cfg in registry["accents"].items():
        decls = _extract_css_block(css, f'[data-vl-accent="{accent_id}"]')
        assert decls["--vl-acc"].lower() == accent_cfg["hex"].lower(), accent_id
        assert decls["--vl-on-acc"].lower() == accent_cfg["on_accent"].lower(), accent_id

    # C21: Style light/dark swatches match --vl-bg/--vl-ink, and dark vs system-dark match identically.
    for style_id, style_cfg in registry["styles"].items():
        light_decls = _extract_css_block(css, f'[data-vl-style="{style_id}"] {{')
        dark_decls = _extract_css_block(
            css,
            f':is([data-color-mode="dark"] [data-vl-style="{style_id}"], [data-color-mode="dark"][data-vl-style="{style_id}"])',
        )
        system_dark_decls = _extract_css_block(
            css,
            f':is([data-color-mode="system"] [data-vl-style="{style_id}"], [data-color-mode="system"][data-vl-style="{style_id}"])',
        )
        assert light_decls["--vl-bg"].lower() == style_cfg["light"][0].lower(), style_id
        assert light_decls["--vl-ink"].lower() == style_cfg["light"][1].lower(), style_id
        assert dark_decls["--vl-bg"].lower() == style_cfg["dark"][0].lower(), style_id
        assert dark_decls["--vl-ink"].lower() == style_cfg["dark"][1].lower(), style_id
        assert dark_decls == system_dark_decls, f"Dark vs system-dark drift in style {style_id}"

    # C21: High-contrast dark rule exists for both dark and system modes with identical tokens.
    hc_dark = _extract_css_block(
        css,
        ':is([data-color-mode="dark"][data-vl-contrast="high"] [data-vl-style],',
    )
    hc_system_dark = _extract_css_block(
        css,
        ':is([data-color-mode="system"][data-vl-contrast="high"] [data-vl-style],',
    )
    assert hc_dark == hc_system_dark


@pytest.mark.parametrize(
    "case",
    _load_component_fixtures()["valid_cases"],
    ids=lambda c: c["id"],
)
def test_component_valid_fixtures(case: dict) -> None:
    normalized = parse_component_yaml(case["kind"], case["source"])
    assert normalized == case["expected_data"]

    rendered = render_component_html(case["kind"], normalized)
    assert rendered == case["expected_html"]

    # Security invariant: zero style/class/id/event attributes or raw scripts.
    assert not re.search(r"\s(?:style|class|id|on[a-z]+)=", rendered, re.IGNORECASE)
    assert "<script" not in rendered.lower()
    assert not re.search(r"<img[^>]+src=['\"]?(?:https?:|//|/)", rendered, re.IGNORECASE)

    if "expected_offline_html" in case:
        offline_rendered = render_component_html(case["kind"], normalized, offline=True)
        assert offline_rendered == case["expected_offline_html"]
        assert "<img" not in offline_rendered.lower()


@pytest.mark.parametrize(
    "case",
    _load_component_fixtures()["data_trim_cases"],
    ids=lambda c: c["id"],
)
def test_component_ascii_trim_fixtures(case: dict) -> None:
    normalized = validate_component(case["kind"], case["data"])
    assert normalized == case["expected_data"]


@pytest.mark.parametrize(
    "case",
    _load_component_fixtures()["refused_cases"],
    ids=lambda c: c["id"],
)
def test_component_refused_fixtures(case: dict) -> None:
    with pytest.raises(ComponentValidationError) as exc_info:
        if "source" in case:
            parse_component_yaml(case["kind"], case["source"])
        else:
            validate_component(case["kind"], case["data"])
    assert case["expect_error"] in str(exc_info.value)


def test_image_src_cap_and_blob_policy() -> None:
    registry = load_registry()
    max_chars = int(registry["limits"]["image_src_max_chars"])
    valid_png = "data:image/png;base64,iVBORw0KGgo="
    assert is_safe_image_src(valid_png)
    assert not is_safe_image_src("blob:https://example.org/abc", allow_blob=False)
    assert is_safe_image_src("blob:https://example.org/abc", allow_blob=True)

    # Server-side figure validation never accepts blob: URLs.
    with pytest.raises(ComponentValidationError, match="base64 raster data:image/"):
        validate_component("figure", {"src": "blob:https://example.org/abc", "alt": "Blob"})

    oversized = "data:image/png;base64," + ("A" * max_chars)
    assert not is_safe_image_src(oversized)
    with pytest.raises(ComponentValidationError, match="maximum image size"):
        validate_component("figure", {"src": oversized, "alt": "Too large"})


def test_component_list_bounds_and_xss_escaping() -> None:
    # Over max_items rejected before descending.
    too_many_stats = [{"label": f"M{i}", "value": str(i)} for i in range(13)]
    with pytest.raises(ComponentValidationError, match="at most 12 items"):
        validate_component("stats", {"items": too_many_stats})

    # Raw HTML / attribute breakouts are escaped verbatim.
    rendered = render_component_html(
        "callout",
        {
            "tone": "info",
            "title": '"><img src=x onerror=alert(1)>',
            "body": "<script>alert('xss')</script> & safe text",
        },
    )
    assert "<script>" not in rendered
    assert "<img" not in rendered
    assert "&quot;&gt;&lt;img src=x onerror=alert(1)&gt;" in rendered
    assert "&lt;script&gt;alert(&#39;xss&#39;)&lt;/script&gt;" in rendered


def test_safe_link_href_parity() -> None:
    assert is_safe_link_href("https://example.org/docs")
    assert is_safe_link_href("http://example.org")
    assert is_safe_link_href("mailto:team@example.org")
    assert is_safe_link_href("/knowledge?space=team&page=release")
    assert is_safe_link_href("#section-1")
    for bad in (
        "",
        "   ",
        "javascript:alert(1)",
        "data:text/html,<script>alert(1)</script>",
        "//evil.example/x",
        "/\\evil.example/x",
        "\\evil.example/x",
        "https://example.org/\x00bad",
        "\ufeffjavascript:alert(1)",
        "\u00a0https://example.org",
        "\u0085/docs",
        "\u001f/docs",
    ):
        assert not is_safe_link_href(bad), bad


@pytest.mark.parametrize(
    "case",
    _load_cover_fixtures()["prng_cases"],
    ids=lambda c: c["seed"] or "<empty>",
)
def test_cover_prng_matches_shared_demo_fixture(case: dict) -> None:
    rand = _mulberry32(case["seed"])
    actual = [rand() for _ in case["values"]]
    assert actual == case["values"]


def test_cover_svg_generation_is_deterministic_and_local_only() -> None:
    registry = load_registry()
    assert render_cover_svg("none", "indigo", "release") == ""
    assert render_cover_svg("unknown", "indigo", "release") == ""

    for cover in registry["covers"]:
        if cover == "none":
            continue
        light_a = render_cover_svg(cover, "indigo", "release-page", dark=False)
        light_b = render_cover_svg(cover, "indigo", "release-page", dark=False)
        dark_a = render_cover_svg(cover, "cyan", "release-page", dark=True)
        assert light_a == light_b
        assert light_a.startswith("<svg ")
        assert light_a.endswith("</svg>")
        assert dark_a.startswith("<svg ")
        assert not re.search(r"(?:https?:|javascript:|<script)", light_a, re.IGNORECASE)
        assert not re.search(r"(?:https?:|javascript:|<script)", dark_a, re.IGNORECASE)


def test_every_css_data_vl_part_is_emitted_by_fixture_components() -> None:
    """C29: Every data-vl-part selector in visual_language.css and offline wiki CSS must match emitted HTML."""
    from knowledge_base.export_html import _STATIC_WIKI_CSS

    emitted_parts: set[str] = set()
    for case in _load_component_fixtures()["valid_cases"]:
        normalized = parse_component_yaml(case["kind"], case["source"])
        for offline in (False, True):
            rendered = render_component_html(case["kind"], normalized, offline=offline)
            emitted_parts.update(re.findall(r'data-vl-part="([^"]+)"', rendered))

    part_re = re.compile(r'data-vl-part="([^"]+)"')
    shared_css = (VL_DIR / "visual_language.css").read_text(encoding="utf-8")
    shared_parts = set(part_re.findall(shared_css))
    offline_parts = set(part_re.findall(_STATIC_WIKI_CSS))

    assert shared_parts <= emitted_parts, f"Stale parts in visual_language.css: {sorted(shared_parts - emitted_parts)}"
    assert offline_parts <= emitted_parts, f"Stale parts in _STATIC_WIKI_CSS: {sorted(offline_parts - emitted_parts)}"


def test_unreadable_design_and_ask_conversation_blocks_cannot_evade_guards_with_anchors_tags_or_directives() -> None:
    from visual_language.ask_conversation import (
        AskConversationValidationError,
        is_saved_ask_conversation_body,
        validate_ask_conversation_mapping,
    )
    from visual_language.design import DesignValidationError, validate_page_design

    for bad_design_body in (
        "---\n&a {design: {style: invalid}}\n---\nBody",
        "---\n!!map {design: {style: invalid}}\n---\nBody",
        "---\n!!str design: {style: invalid}\n---\nBody",
        "---\n%TAG !u! tag:example.com,2026:\n!u!map {design: {style: invalid}}\n---\nBody",
        '---\n  title: "a\nb"\n  design: *alias\n---\nBody',
    ):
        with pytest.raises(DesignValidationError):
            validate_page_design(bad_design_body)

    # Nested `design:` keys beneath another top-level mapping remain ignored.
    assert validate_page_design("---\nmeta: &a\n  design: invalid\n---\nBody") is None

    for bad_ask_body in (
        "---\n&a {ask_conversation: {thread_id: bad}}\n---\nBody",
        "---\n!!str ask_conversation: *alias\n---\nBody",
        '---\n  title: "a\nb"\n  ask_conversation: *alias\n---\nBody',
    ):
        assert is_saved_ask_conversation_body(bad_ask_body) is True

    # Control-character-only proposal.page values must be rejected, not stripped away.
    with pytest.raises(AskConversationValidationError):
        validate_ask_conversation_mapping(
            {
                "thread_id": "thread-1",
                "started_at": "2026-01-01T00:00:00Z",
                "ended_at": "2026-01-01T00:01:00Z",
                "message_count": 1,
                "thread_name": "Test",
                "proposals": [{"id": "p1", "page": "\x0b"}],
            }
        )


def test_validate_component_rejects_non_string_mapping_keys() -> None:
    with pytest.raises(ComponentValidationError, match="must be strings"):
        validate_component("callout", {1: "bad", "body": "hello"})  # type: ignore[dict-item]
