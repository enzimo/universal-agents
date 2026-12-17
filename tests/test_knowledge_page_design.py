"""Unit tests for page/site design front-matter parsing, validation, and rewrites."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from visual_language import (
    DesignValidationError,
    PageDesign,
    YamlSubsetError,
    load_registry,
    merge_front_matter,
    parse_front_matter,
    parse_yaml_subset,
    resolve_page_design_lenient,
    rewrite_design_front_matter,
    strip_front_matter,
    validate_page_design,
    validate_site_design,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
FRONT_MATTER_FIXTURE = REPO_ROOT / "visual_language" / "fixtures" / "front_matter.json"


def _load_front_matter_fixtures() -> dict:
    return json.loads(FRONT_MATTER_FIXTURE.read_text(encoding="utf-8"))


@pytest.mark.parametrize(
    "case",
    _load_front_matter_fixtures()["parse_cases"],
    ids=lambda c: c["id"],
)
def test_front_matter_parse_fixtures(case: dict) -> None:
    if "expect_error" in case:
        with pytest.raises(DesignValidationError) as exc_info:
            validate_page_design(case["source"])
        assert case["expect_error"] in str(exc_info.value)
        return

    parsed = parse_front_matter(case["source"])
    assert parsed.has_front_matter is case["has_front_matter"]

    if "unreadable_error" in case:
        assert parsed.unreadable_reason is not None
        assert case["unreadable_error"] in parsed.unreadable_reason
        assert parsed.data == {}
    else:
        assert parsed.unreadable_reason is None
        assert parsed.data == case["expected_data"]

    design = validate_page_design(case["source"])
    if case["expected_design"] is None:
        assert design is None
    else:
        assert design is not None
        assert design.to_dict() == case["expected_design"]

    assert strip_front_matter(case["source"]) == case["expected_stripped_body"]

    if "expected_export_blocks" in case:
        exported = merge_front_matter({"title": "Exported", "slug": "page"}, case["source"])
        assert exported.startswith("---\n")
        assert exported.count("\n---\n") == case["expected_export_blocks"]
        assert case["expected_stripped_body"] in exported


@pytest.mark.parametrize(
    "case",
    _load_front_matter_fixtures()["rewrite_cases"],
    ids=lambda c: c["id"],
)
def test_front_matter_rewrite_fixtures(case: dict) -> None:
    if "expect_error" in case:
        with pytest.raises(DesignValidationError) as exc_info:
            rewrite_design_front_matter(case["source"], case["new_design"])
        assert case["expect_error"] in str(exc_info.value)
        return

    rewritten = rewrite_design_front_matter(case["source"], case["new_design"])
    assert rewritten == case["expected"]


def test_lone_surrogate_in_front_matter_refused_plainly_without_unicode_encode_error() -> None:
    # Unpaired surrogate without design: does not raise UnicodeEncodeError,
    # accepted on write, hidden on strip, single block on export.
    no_design = "---\ntitle: bad\ud800value\n---\n\nBody.\n"
    parsed = parse_front_matter(no_design)
    assert parsed.has_front_matter
    assert parsed.unreadable_reason is not None
    assert "surrogate" in parsed.unreadable_reason
    assert validate_page_design(no_design) is None
    assert strip_front_matter(no_design) == "Body.\n"
    exported = merge_front_matter({"title": "T"}, no_design)
    assert exported.count("\n---\n") == 1

    # Unpaired surrogate with design: refused plainly as DesignValidationError.
    with_design = "---\ndesign:\n  style: studio\ntitle: bad\ud800value\n---\n\nBody.\n"
    with pytest.raises(DesignValidationError, match="surrogate"):
        validate_page_design(with_design)


def test_rewrite_refuses_8kb_overflow_and_unreadable_front_matter() -> None:
    near_limit = f"---\nnote: {'a' * 8160}\n---\nBody.\n"
    with pytest.raises(DesignValidationError, match="Design panel cannot change safely"):
        rewrite_design_front_matter(near_limit, {"style": "studio"})

    unreadable = "---\ntags: &t [a, b]\naliases: *t\n---\nBody.\n"
    with pytest.raises(DesignValidationError, match="Design panel cannot change safely"):
        rewrite_design_front_matter(unreadable, {"style": "studio"})


def test_all_registry_styles_accents_covers_types_layouts_validate() -> None:
    registry = load_registry()
    for style_id, style_cfg in registry["styles"].items():
        body = f"---\ndesign:\n  style: {style_id}\n---\n\n# Page\n"
        resolved = validate_page_design(body)
        assert resolved == PageDesign(
            style=style_id,
            accent=style_cfg["accent"],
            cover=style_cfg["cover"],
            type=style_cfg["type"],
            layout=style_cfg["layout"],
        )

    for accent in registry["accents"]:
        assert validate_page_design(f"---\ndesign:\n  accent: {accent}\n---\nBody") is not None
    for cover in registry["covers"]:
        assert validate_page_design(f"---\ndesign:\n  cover: {cover}\n---\nBody") is not None
    for type_name in registry["types"]:
        assert validate_page_design(f"---\ndesign:\n  type: {type_name}\n---\nBody") is not None
    for layout in registry["layouts"]:
        assert validate_page_design(f"---\ndesign:\n  layout: {layout}\n---\nBody") is not None


def test_narrow_front_matter_bounds_ignore_oversized_blocks() -> None:
    # Over 50 lines between leading --- and closing --- is treated as ordinary text.
    many_lines = "---\n" + "".join(f"k{i}: v{i}\n" for i in range(55)) + "---\nBody.\n"
    parsed = parse_front_matter(many_lines)
    assert not parsed.has_front_matter
    assert validate_page_design(many_lines) is None
    assert strip_front_matter(many_lines) == many_lines

    # Over 8 KB between leading --- and closing --- is treated as ordinary text.
    huge_val = "x" * 9000
    huge_block = f"---\nnote: {huge_val}\n---\nBody.\n"
    parsed_huge = parse_front_matter(huge_block)
    assert not parsed_huge.has_front_matter
    assert validate_page_design(huge_block) is None


def test_lenient_reader_ignores_unknown_values() -> None:
    legacy = (
        "---\n"
        "design:\n"
        "  style: legacy-theme\n"
        "  accent: cyan\n"
        "  cover: unknown-cover\n"
        "  extra_field: ignored\n"
        "---\n\n"
        "Readable body.\n"
    )
    resolved = resolve_page_design_lenient(legacy)
    assert resolved == PageDesign(
        style="studio",
        accent="cyan",
        cover="facets",
        type="literary",
        layout="reference",
    )
    assert strip_front_matter(legacy) == "Readable body.\n"

    non_mapping = "---\ndesign: studio\n---\n\nStill readable.\n"
    assert resolve_page_design_lenient(non_mapping) is None
    assert strip_front_matter(non_mapping) == "Still readable.\n"


def test_validate_site_design() -> None:
    assert validate_site_design(None) is None
    resolved = validate_site_design({"style": "dossier", "accent": "teal"})
    assert resolved == PageDesign(
        style="dossier",
        accent="teal",
        cover="none",
        type="modern",
        layout="wide",
    )
    with pytest.raises(DesignValidationError, match="must be a mapping"):
        validate_site_design("dossier")
    with pytest.raises(DesignValidationError, match="Unknown site design field"):
        validate_site_design({"style": "studio", "script": "alert(1)"})
    with pytest.raises(DesignValidationError, match="Unknown site design cover"):
        validate_site_design({"style": "studio", "cover": "rainbow"})


def test_merge_front_matter_produces_single_block_keeping_design() -> None:
    page_body = (
        "---\n"
        "title: Author title should be overridden\n"
        "owner: Platform\n"
        "design:\n"
        "  style: blueprint\n"
        "  accent: cyan\n"
        "---\n\n"
        "# Heading\n\nBody.\n"
    )
    merged = merge_front_matter(
        {"title": "Authoritative title", "slug": "net", "revision": 4},
        page_body,
    )
    # Exactly one front-matter block at the top.
    assert merged.startswith("---\n")
    assert merged.count("\n---\n") == 1
    parsed = parse_front_matter(merged)
    assert parsed.has_front_matter
    assert parsed.data["title"] == "Authoritative title"
    assert parsed.data["slug"] == "net"
    assert parsed.data["owner"] == "Platform"
    assert parsed.data["design"] == {"style": "blueprint", "accent": "cyan"}
    assert parsed.body.strip() == "# Heading\n\nBody."


def test_yaml_subset_guards() -> None:
    with pytest.raises(YamlSubsetError, match="Multiple YAML documents"):
        parse_yaml_subset("a: 1\n---\nb: 2\n")

    with pytest.raises(YamlSubsetError, match="nesting exceeds"):
        parse_yaml_subset("a: {b: {c: {d: 1}}}", max_depth=3)

    with pytest.raises(YamlSubsetError, match="exceeds the limit"):
        parse_yaml_subset("\n".join(f"k{i}: v{i}" for i in range(20)), max_nodes=10)

    with pytest.raises(YamlSubsetError, match="mapping keys must be strings"):
        parse_yaml_subset("? [a, b]\n: val\n")

    with pytest.raises(YamlSubsetError, match="directives"):
        parse_yaml_subset("%YAML 1.2\n---\na: 1\n")
