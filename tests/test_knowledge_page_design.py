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
    if "has_front_matter" in case:
        parsed = parse_front_matter(case["source"])
        assert parsed.has_front_matter is case["has_front_matter"]
        if "unreadable_error" in case:
            assert parsed.unreadable_reason is not None
            assert case["unreadable_error"] in parsed.unreadable_reason
            assert parsed.data == {}
        else:
            assert parsed.unreadable_reason is None
            assert parsed.data == case["expected_data"]
        assert strip_front_matter(case["source"]) == case["expected_stripped_body"]

    if "expect_error" in case:
        with pytest.raises(DesignValidationError) as exc_info:
            validate_page_design(case["source"])
        assert case["expect_error"] in str(exc_info.value)
        if case.get("has_front_matter") is False:
            assert resolve_page_design_lenient(case["source"]) is None
        return

    design = validate_page_design(case["source"])
    if case["expected_design"] is None:
        assert design is None
    else:
        assert design is not None
        assert design.to_dict() == case["expected_design"]

    if "expected_export_blocks" in case:
        exported = merge_front_matter({"title": "Exported", "slug": "page"}, case["source"])
        assert exported.startswith("---\n")
        assert exported.count("\n---\n") == case["expected_export_blocks"]
        assert case["expected_stripped_body"] in exported
        header_block = exported.split("\n---\n", 1)[0]
        for expected_comment in case.get("expected_export_comments", ()):
            assert expected_comment in header_block
        reparsed = parse_front_matter(exported)
        assert reparsed.has_front_matter
        assert reparsed.unreadable_reason is None
        assert reparsed.data["title"] == "Exported"
        assert reparsed.data["slug"] == "page"
    elif case.get("has_front_matter") is False:
        exported = merge_front_matter({"title": "Exported", "slug": "page"}, case["source"])
        assert exported.endswith(case["source"])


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
    # stays ordinary page text on read/strip/export, and is accepted on write (C23).
    no_design = "---\ntitle: bad\ud800value\n---\n\nBody.\n"
    parsed = parse_front_matter(no_design)
    assert not parsed.has_front_matter
    assert parsed.unreadable_reason is None
    assert validate_page_design(no_design) is None
    assert strip_front_matter(no_design) == no_design
    exported = merge_front_matter({"title": "T"}, no_design)
    assert exported.endswith(no_design)

    # Unpaired surrogate with design: page text on read, refused plainly on write (C23, C24).
    with_design = "---\ndesign:\n  style: studio\ntitle: bad\ud800value\n---\n\nBody.\n"
    assert not parse_front_matter(with_design).has_front_matter
    with pytest.raises(DesignValidationError, match="surrogate"):
        validate_page_design(with_design)


def test_rewrite_refuses_8kb_overflow_and_unreadable_front_matter() -> None:
    near_limit = f"---\nnote: {'a' * 8160}\n---\nBody.\n"
    with pytest.raises(
        DesignValidationError,
        match=r"front matter is too long to add a design \(limit 50 lines, 8 KB\)",
    ):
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
    # Exactly one front-matter block at the top; overridden author keys kept as comments (C30).
    assert merged.startswith("---\n")
    assert merged.count("\n---\n") == 1
    header_block = merged.split("\n---\n", 1)[0]
    assert "# page front matter keys replaced by the export:" in header_block
    assert "# title: Author title should be overridden" in header_block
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


def _make_knowledge_service(tmp_path: Path):
    from knowledge_base.service import KnowledgeService
    from runtime_settings.knowledge import KnowledgeSettings
    from storage.knowledge_repository import create_knowledge_repository
    from tests.knowledge_support import NOW, knowledge_storage

    with knowledge_storage("sqlite", tmp_path) as settings:
        repo = create_knowledge_repository(settings)
        return KnowledgeService(repo, settings=KnowledgeSettings(), clock=lambda: NOW)


def test_knowledge_service_revert_archive_metadata_and_preupgrade_proposal(tmp_path: Path) -> None:
    """C07 + C28: Revert refuses invalid designs; archive, metadata-only edits, and leading rules succeed; pre-upgrade proposals validate on publish."""
    from custom_messages.records.knowledge import (
        CODE_INVALID,
        KnowledgeContribution,
        KnowledgeError,
        PageChange,
        PageDraft,
        PageKey,
    )
    from knowledge_base.service import DraftInput
    from knowledge_base.text import text_fingerprint
    from ua_kernel.knowledge.vocabulary import (
        ChangeKind,
        ContributionKind,
        ContributionStatus,
        KnowledgeSpace,
        PageStatus,
    )
    from tests.knowledge_support import NOW, agent, person

    service = _make_knowledge_service(tmp_path)
    repo = service._repository
    alice = person("person_alice")
    writer = agent("agent_writer", person="person_alice")

    # Seed a pre-upgrade revision whose body carries an unknown design style directly via the store.
    legacy_invalid_body = "---\ndesign:\n  style: old-theme\n---\n\nLegacy content."
    key = PageKey(alice.team_id, KnowledgeSpace.TEAM, "", "legacy-designed")
    seeded_draft = PageDraft("Legacy Designed", "reference", "Old summary", ("ops",), legacy_invalid_body, "")
    rev1 = repo.apply_page_change(
        PageChange(
            key=key,
            base_revision=0,
            draft=seeded_draft,
            status=PageStatus.ACTIVE,
            change_kind=ChangeKind.CREATE,
            change_summary="Pre-upgrade seed",
            actor=alice,
            link_targets=(),
            fingerprint=text_fingerprint(
                seeded_draft.title,
                seeded_draft.page_type,
                seeded_draft.summary,
                "ops",
                seeded_draft.body,
                PageStatus.ACTIVE.value,
            ),
        ),
        limits=None,
        now=NOW,
    )
    assert rev1.revision == 1

    # 1. Metadata-only edit (no body supplied) on a page with a stored invalid design succeeds and keeps body untouched.
    meta_edit = service.write(
        alice,
        "team/legacy-designed",
        DraftInput(title="Legacy Designed Renamed", summary="Updated summary"),
        base_revision=rev1.revision,
    )
    assert meta_edit.page is not None
    assert meta_edit.page.revision == 2
    assert meta_edit.page.body == legacy_invalid_body

    # 2. Updating the body to a valid design creates revision 3, then revision 4.
    rev3 = service.write(
        alice,
        "team/legacy-designed",
        DraftInput(body="---\ndesign:\n  style: studio\n---\n\nFixed content."),
        base_revision=meta_edit.page.revision,
    )
    assert rev3.page is not None and rev3.page.revision == 3
    rev4 = service.write(
        alice,
        "team/legacy-designed",
        DraftInput(body="---\ndesign:\n  style: editorial\n---\n\nNewer content."),
        base_revision=rev3.page.revision,
    )
    assert rev4.page is not None and rev4.page.revision == 4

    # 3. revert() to revision 1 (invalid design) is refused with a plain message naming revision 1 and advising to edit.
    with pytest.raises(KnowledgeError) as revert_exc:
        service.revert(
            alice,
            "team/legacy-designed",
            to_revision=1,
            base_revision=rev4.page.revision,
            reason="Roll back",
        )
    assert revert_exc.value.code == CODE_INVALID
    assert "Revision 1" in revert_exc.value.message
    assert "Unknown page design style" in revert_exc.value.message
    assert "Edit the page instead" in revert_exc.value.message

    # 4. revert() to revision 3 (valid design) succeeds.
    reverted = service.revert(
        alice,
        "team/legacy-designed",
        to_revision=3,
        base_revision=rev4.page.revision,
        reason="Restore clean design",
    )
    assert reverted.page is not None
    assert "style: studio" in reverted.page.body

    # 5. archive() on a page whose current stored body has an invalid design succeeds (C07).
    archive_key = PageKey(alice.team_id, KnowledgeSpace.TEAM, "", "legacy-to-archive")
    arch_seed = repo.apply_page_change(
        PageChange(
            key=archive_key,
            base_revision=0,
            draft=seeded_draft,
            status=PageStatus.ACTIVE,
            change_kind=ChangeKind.CREATE,
            change_summary="Pre-upgrade seed",
            actor=alice,
            link_targets=(),
            fingerprint=text_fingerprint(
                seeded_draft.title,
                seeded_draft.page_type,
                seeded_draft.summary,
                "ops",
                seeded_draft.body,
                PageStatus.ACTIVE.value,
            ),
        ),
        limits=None,
        now=NOW,
    )
    archived = service.archive(
        alice,
        "team/legacy-to-archive",
        base_revision=arch_seed.revision,
        reason="Retired page",
    )
    assert archived.page is not None
    assert archived.page.status is PageStatus.ARCHIVED
    assert archived.page.body == legacy_invalid_body

    # 6. A page opening with an ordinary horizontal rule is never refused on write (C07).
    hr_body = "---\n\nOpening paragraph under a horizontal rule.\n\n---\n\nSecond section."
    hr_created = service.write(
        alice,
        "team/horizontal-rule",
        DraftInput(title="Horizontal Rule", body=hr_body),
    )
    assert hr_created.page is not None
    assert hr_created.page.body == hr_body

    # 7. Pre-upgrade pending proposal stored with an invalid design is refused on publish,
    #    and succeeds once the reviewer supplies corrected text.
    preupgrade_proposal = KnowledgeContribution(
        contribution_id="kc_preupgrade_invalid",
        team_id=alice.team_id,
        owner_person_id=alice.work_person_id,
        kind=ContributionKind.CREATE,
        page_id="",
        slug="preupgrade-proposal",
        base_revision=0,
        title="Pre-upgrade Proposal",
        page_type="reference",
        summary="Stored before release",
        tags=("ops",),
        body=legacy_invalid_body,
        change_summary="Proposed before upgrade",
        review_kinds=(),
        status=ContributionStatus.PENDING,
        actor_kind=writer.kind.value,
        actor_id=writer.actor_id,
        actor_agent_type=writer.agent_type,
        task_id=writer.task_id,
        work_id=writer.work_id,
        created_at_utc="",
        decided_at_utc=None,
        decided_by_kind="",
        decided_by_id="",
        decision_reason="",
        published_revision=0,
    )
    repo.add_contribution(preupgrade_proposal, limits=None, now=NOW)

    with pytest.raises(KnowledgeError) as pub_exc:
        service.publish_contribution(alice, preupgrade_proposal.contribution_id)
    assert pub_exc.value.code == CODE_INVALID
    assert "Unknown page design style" in pub_exc.value.message

    fixed_pub = service.publish_contribution(
        alice,
        preupgrade_proposal.contribution_id,
        draft=DraftInput(body="---\ndesign:\n  style: atlas\n---\n\nCorrected content."),
    )
    assert fixed_pub.page is not None
    assert "style: atlas" in fixed_pub.page.body


def test_knowledge_service_validates_design_across_all_write_paths(tmp_path: Path) -> None:
    from custom_messages.records.knowledge import CODE_INVALID, KnowledgeError
    from knowledge_base.service import DraftInput
    from tests.knowledge_support import agent, person

    service = _make_knowledge_service(tmp_path)
    alice = person("person_alice")
    writer = agent("agent_writer", person="person_alice")
    system_curator = agent("agent_curator")

    # 1. Person direct create with valid design succeeds and preserves unrelated front matter verbatim.
    valid_body = (
        "---\n"
        "# Keep this comment\n"
        "owner: Platform\n"
        "design:\n"
        "  style: blueprint\n"
        "  accent: cyan\n"
        "  cover: grid\n"
        "  type: technical\n"
        "  layout: reference\n"
        "---\n\n"
        "# Network topology\n\nSee [[release-process]]."
    )
    created = service.write(
        alice,
        "team/network-topology",
        DraftInput(title="Network topology", body=valid_body),
    )
    assert created.page is not None
    assert created.page.body == valid_body

    # 2. Person direct create and edit refuse unknown style, non-mapping design, and broken YAML with design:.
    for bad_body, match in (
        ("---\ndesign:\n  style: cyber-neon\n---\nBody.", "Unknown page design style"),
        ("---\ndesign: studio\n---\nBody.", "must be a mapping"),
        ("---\ndesign:\n  style: studio\ntitle: \"unterminated\n---\nBody.", "Invalid YAML syntax"),
        ("---\ndesign:\n  style: studio\ntitle: a\u2028b\n---\nBody.", "line-break"),
    ):
        with pytest.raises(KnowledgeError) as exc_info:
            service.write(alice, "team/bad-design", DraftInput(title="Bad", body=bad_body))
        assert exc_info.value.code == CODE_INVALID
        assert match in exc_info.value.message

        with pytest.raises(KnowledgeError) as edit_exc:
            service.write(
                alice,
                "team/network-topology",
                DraftInput(body=bad_body),
                base_revision=created.page.revision,
            )
        assert edit_exc.value.code == CODE_INVALID
        assert match in edit_exc.value.message

    # 3. Agent proposing a team page change is also refused on invalid design and creates proposal on valid design.
    with pytest.raises(KnowledgeError) as agent_exc:
        service.write(
            writer,
            "team/network-topology",
            DraftInput(body="---\ndesign:\n  cover: rainbow\n---\nUpdated."),
            base_revision=created.page.revision,
        )
    assert agent_exc.value.code == CODE_INVALID
    assert "Unknown page design cover" in agent_exc.value.message

    proposed = service.write(
        writer,
        "team/network-topology",
        DraftInput(
            body="---\ndesign:\n  style: dossier\n  accent: teal\n---\nUpdated.",
        ),
        base_revision=created.page.revision,
    )
    assert proposed.contribution is not None

    # 4. publish_contribution refuses an invalid edited design and succeeds when valid.
    with pytest.raises(KnowledgeError) as pub_exc:
        service.publish_contribution(
            alice,
            proposed.contribution.contribution_id,
            draft=DraftInput(body="---\ndesign:\n  type: comic-sans\n---\nEdited."),
        )
    assert pub_exc.value.code == CODE_INVALID
    assert "Unknown page design type" in pub_exc.value.message

    published = service.publish_contribution(alice, proposed.contribution.contribution_id)
    assert published.page is not None
    assert "style: dossier" in published.page.body

    # 5. merge() refuses an invalid design in the merged body.
    other = service.write(
        alice, "team/old-topology", DraftInput(title="Old topology", body="Legacy notes.")
    )
    assert other.page is not None
    with pytest.raises(KnowledgeError) as merge_exc:
        service.merge(
            system_curator,
            "team/old-topology",
            "team/network-topology",
            DraftInput(body="---\ndesign:\n  layout: mega\n---\nMerged."),
            base_revision=published.page.revision,
            source_revision=other.page.revision,
        )
    assert merge_exc.value.code == CODE_INVALID
    assert "Unknown page design layout" in merge_exc.value.message


def test_knowledge_service_keeps_legacy_unreadable_front_matter_editable_and_notes_data_image_limit(
    tmp_path: Path,
) -> None:
    from custom_messages.records.knowledge import CODE_INVALID, KnowledgeError
    from knowledge_base.service import DraftInput
    from tests.knowledge_support import person

    service = _make_knowledge_service(tmp_path)
    alice = person("person_alice")

    # Unreadable legacy front matter WITHOUT design: stays writable and editable (C15).
    legacy_body = "---\ntags: &t [a, b]\naliases: *t\n---\n\nLegacy content."
    created = service.write(alice, "team/legacy", DraftInput(title="Legacy", body=legacy_body))
    assert created.page is not None

    # Metadata-only edit (empty body) succeeds cleanly without re-validating untouched body.
    meta_only = service.write(
        alice,
        "team/legacy",
        DraftInput(title="Legacy Renamed", summary="Updated summary"),
        base_revision=created.page.revision,
    )
    assert meta_only.page is not None
    assert meta_only.page.body == legacy_body

    # C22: Over-limit body containing data:image/ explains that embedded images count toward the limit.
    huge_img = f"```ua-figure\nsrc: data:image/png;base64,{'A' * 25000}\nalt: Big\n```"
    with pytest.raises(KnowledgeError) as exc_info:
        service.write(alice, "team/big-img", DraftInput(title="Big", body=huge_img))
    assert exc_info.value.code == CODE_INVALID
    assert "Embedded images count toward the page limit" in exc_info.value.message


def test_knowledge_text_link_extraction_preserves_front_matter_links(tmp_path: Path) -> None:
    """C31: Links written inside front matter keep counting as links (the old rule).

    Stored rows, backlinks, Wiki Health, offline HTML backlinks, and team transfer
    validation all agree without an upgrade step, while rendered display hides the
    front-matter block.
    """
    from knowledge_base.text import link_targets, parse_links, written_links
    from ua_kernel.knowledge.vocabulary import KnowledgeSpace

    body = (
        "---\n"
        "related: \"[[team/release-process]]\"\n"
        "owner: Platform\n"
        "design:\n"
        "  style: studio\n"
        "---\n\n"
        "See the runbook.\n"
    )
    assert parse_links(body) == ["team/release-process"]
    assert written_links(body) == [("team/release-process", "team/release-process")]
    assert link_targets(KnowledgeSpace.TEAM, body) == ((KnowledgeSpace.TEAM, "release-process"),)
    assert strip_front_matter(body) == "See the runbook.\n"

    from knowledge_base.service import DraftInput
    from tests.knowledge_support import person as make_person

    service = _make_knowledge_service(tmp_path)
    alice = make_person("person_alice")
    service.write(
        alice,
        "team/release-process",
        DraftInput(title="Release Process", body="Steps to ship."),
    )
    source = service.write(
        alice,
        "team/deploy-notes",
        DraftInput(title="Deploy Notes", body=body),
    ).page
    assert source is not None
    assert [(link.space, link.slug, link.exists) for link in service.page_links(source, source.body)] == [
        ("team", "release-process", True)
    ]
    target_detail = service.read(alice, "team/release-process")
    assert [backlink.slug for backlink in target_detail.backlinks] == ["deploy-notes"]


def test_knowledge_service_validates_ua_component_fences_across_write_paths(tmp_path: Path) -> None:
    """C47: KnowledgeService refuses invalid or unknown added/changed ua-* blocks on write paths while keeping unchanged legacy fences editable."""
    from custom_messages.records.knowledge import CODE_INVALID, KnowledgeError
    from knowledge_base.service import DraftInput
    from tests.knowledge_support import TEAM, agent as make_agent, person as make_person

    service = _make_knowledge_service(tmp_path)
    alice = make_person("person_alice")
    lead = make_agent("agent_lead", person="person_alice", agent_type="TeamArchitect")

    valid_body = (
        "## Overview\n\n"
        "```ua-callout\n"
        "tone: note\n"
        "title: Release freeze\n"
        "body: Freeze starts Thursday at 18:00 UTC.\n"
        "```\n"
    )
    created = service.write(alice, "team/release-notes", DraftInput(title="Release Notes", body=valid_body))
    assert created.page is not None

    # 1. Unknown component fence on create is refused with a plain message naming the block.
    unknown_body = "```ua-infobx\ntitle: Typo\nrows:\n  - label: Owner\n    value: Ops\n```\n"
    with pytest.raises(KnowledgeError) as exc_unknown:
        service.write(alice, "team/bad-unknown", DraftInput(title="Bad Unknown", body=unknown_body))
    assert exc_unknown.value.code == CODE_INVALID
    assert "ua-infobx" in exc_unknown.value.message
    assert "Unknown component" in exc_unknown.value.message

    # 2. Invalid field / unknown tone on edit (person) is refused.
    bad_tone_body = "```ua-callout\ntone: neon\nbody: Invalid tone.\n```\n"
    with pytest.raises(KnowledgeError) as exc_tone:
        service.write(
            alice,
            "team/release-notes",
            DraftInput(body=bad_tone_body),
            base_revision=created.page.revision,
        )
    assert exc_tone.value.code == CODE_INVALID
    assert "ua-callout" in exc_tone.value.message

    # 3. Unknown field on agent team proposal is refused before creating a contribution.
    bad_field_body = "```ua-callout\ntone: note\nbody: Text\nextra_field: nope\n```\n"
    with pytest.raises(KnowledgeError) as exc_agent:
        service.write(
            lead,
            "team/release-notes",
            DraftInput(body=bad_field_body),
            base_revision=created.page.revision,
        )
    assert exc_agent.value.code == CODE_INVALID
    assert "ua-callout" in exc_agent.value.message

    # 4. Pre-upgrade page with an invalid ua-* block remains editable when that block is untouched (C07 + C47),
    #    while modifying it or adding another bad ua-* block is refused.
    from custom_messages.records.knowledge import PageChange, PageDraft, PageKey
    from tests.knowledge_support import NOW
    from ua_kernel.knowledge.vocabulary import ChangeKind, KnowledgeSpace, PageStatus

    legacy_fence = "```ua-legacy\nbroken: true\n```"
    legacy_body = f"Intro paragraph.\n\n{legacy_fence}\n"
    legacy_page = service._repository.apply_page_change(
        PageChange(
            key=PageKey(TEAM, KnowledgeSpace.TEAM, "", "legacy-blocks"),
            base_revision=0,
            draft=PageDraft("Legacy Blocks", "reference", "", (), legacy_body, ""),
            status=PageStatus.ACTIVE,
            change_kind=ChangeKind.CREATE,
            change_summary="Pre-upgrade page",
            actor=alice,
            link_targets=(),
            fingerprint="fp-legacy-blocks-1",
        ),
        limits=None,
        now=NOW,
    )

    # Editing unrelated prose while leaving the legacy ua-legacy block intact succeeds.
    edited_legacy = service.write(
        alice,
        "team/legacy-blocks",
        DraftInput(body=f"Updated intro paragraph.\n\n{legacy_fence}\n"),
        base_revision=legacy_page.revision,
    )
    assert edited_legacy.page is not None

    # Editing the broken block itself is refused.
    with pytest.raises(KnowledgeError) as exc_mod:
        service.write(
            alice,
            "team/legacy-blocks",
            DraftInput(body="Updated intro.\n\n```ua-legacy\nbroken: still_bad\n```\n"),
            base_revision=edited_legacy.page.revision,
        )
    assert exc_mod.value.code == CODE_INVALID
    assert "ua-legacy" in exc_mod.value.message

    # Fixing the block removes it, and reverting back to revision 1 (which reintroduces ua-legacy) is refused.
    fixed_legacy = service.write(
        alice,
        "team/legacy-blocks",
        DraftInput(body="Cleaned up page without legacy block."),
        base_revision=edited_legacy.page.revision,
    )
    assert fixed_legacy.page is not None
    with pytest.raises(KnowledgeError) as exc_revert:
        service.revert(
            alice,
            "team/legacy-blocks",
            to_revision=1,
            base_revision=fixed_legacy.page.revision,
            reason="Check revert guard",
        )
    assert exc_revert.value.code == CODE_INVALID
    assert "Revision 1" in exc_revert.value.message
    assert "ua-legacy" in exc_revert.value.message

    # 5. merge() introducing a new invalid ua-* block is refused.
    source = service.write(alice, "team/merge-src", DraftInput(title="Merge Src", body="Source text.")).page
    assert source is not None
    with pytest.raises(KnowledgeError) as exc_merge:
        service.merge(
            alice,
            "team/merge-src",
            "team/release-notes",
            DraftInput(body="Merged\n\n```ua-infobx\ntitle: Oops\n```\n"),
            base_revision=created.page.revision,
            source_revision=source.revision,
        )
    assert exc_merge.value.code == CODE_INVALID
    assert "ua-infobx" in exc_merge.value.message

    # 6. F24: merge() allows keeping an unchanged legacy invalid ua-* block already present in the source page.
    legacy_source_block = "```ua-legacy-src\ntitle: Old source widget\n```"
    legacy_source_body = f"Legacy source intro.\n\n{legacy_source_block}\n"
    legacy_source = service._repository.apply_page_change(
        PageChange(
            key=PageKey(TEAM, KnowledgeSpace.TEAM, "", "merge-legacy-src"),
            base_revision=0,
            draft=PageDraft("Legacy Merge Src", "reference", "", (), legacy_source_body, ""),
            status=PageStatus.ACTIVE,
            change_kind=ChangeKind.CREATE,
            change_summary="Pre-upgrade legacy source block",
            actor=alice,
            link_targets=(),
            fingerprint="fp-legacy-merge-src-1",
        ),
        limits=None,
        now=NOW,
    )

    merged_legacy = service.merge(
        alice,
        "team/merge-legacy-src",
        "team/release-notes",
        DraftInput(body=f"Merged target content.\n\n{legacy_source_block}\n"),
        base_revision=created.page.revision,
        source_revision=legacy_source.revision,
    )
    assert merged_legacy.target is not None
    assert legacy_source_block in merged_legacy.target.body


def test_knowledge_write_and_team_lead_prompt_document_ua_component_fences() -> None:
    """C47: Agents are told the ua-<component> fence format and all 10 component names."""
    from custom_tools.providers.knowledge import knowledge_write

    component_names = sorted(load_registry()["components"].keys())
    doc = knowledge_write.__doc__ or ""
    assert "ua-<component>" in doc
    for name in component_names:
        assert name in doc, f"Missing component '{name}' in knowledge_write docstring"

    prompt_path = REPO_ROOT / "ua_definitions" / "agent_definitions" / "prompts" / "team_architect.md"
    prompt_text = prompt_path.read_text(encoding="utf-8")
    assert "ua-<component>" in prompt_text
    for name in component_names:
        assert name in prompt_text, f"Missing component '{name}' in team_architect.md"
