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

REPO_ROOT = Path(__file__).resolve().parents[1]
VL_DIR = REPO_ROOT / "visual_language"
COMPONENTS_FIXTURE = VL_DIR / "fixtures" / "components.json"


def _load_component_fixtures() -> dict:
    return json.loads(COMPONENTS_FIXTURE.read_text(encoding="utf-8"))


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

    for family in ("Inter", "Fraunces", "Newsreader", "JetBrains Mono", "Instrument Serif", "Space Grotesk"):
        assert family.lower().replace(" ", "-") in licenses.lower()

    for style_id in registry["styles"]:
        assert f'[data-vl-style="{style_id}"]' in css
        assert f'[data-color-mode="dark"] [data-vl-style="{style_id}"]' in css
    for accent_id in registry["accents"]:
        assert f'[data-vl-accent="{accent_id}"]' in css
    for type_id in registry["types"]:
        assert f'[data-vl-type="{type_id}"]' in css
    for layout_id in registry["layouts"]:
        assert f'[data-vl-layout="{layout_id}"]' in css
    for comp_id in registry["components"]:
        assert f'[data-vl-component="{comp_id}"]' in css
    assert ":root[data-vl-style]" in css
    assert '[data-vl-contrast="high"]' in css
    assert "@media (prefers-contrast: more)" in css
    assert "@media (prefers-color-scheme: dark)" in css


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
    _load_component_fixtures()["refused_cases"],
    ids=lambda c: c["id"],
)
def test_component_refused_fixtures(case: dict) -> None:
    with pytest.raises(ComponentValidationError) as exc_info:
        parse_component_yaml(case["kind"], case["source"])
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
    ):
        assert not is_safe_link_href(bad), bad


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
