"""Unit tests for proposed web API tool change diffs and ProposalCompiler validation (Checkpoint 6b)."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pytest

from access_catalog.catalog import load_catalog
from access_catalog.instance_tools import proposed_tool_path, write_instance_tool
from access_control.account_sharing import TeamAccountSharing
from access_control.proposals import (
    ProposalCompiler,
    ProposalRefused,
    proposal_summary,
    with_tool_change_baselines,
)
from custom_messages.contracts.access_v2 import (
    AccessLevel,
    AccessProposalV1,
    AccountLinkV1,
    CredentialInjectionV1,
    HttpRouteV1,
    InjectionPlacement,
    LinkOwnerKind,
    LinkPurpose,
    ProposedAccountLinkV1,
    ProposedGrantV1,
    ProposedHttpToolChangeV1,
    ProposedHttpToolV1,
    SubjectKind,
    SubjectRefV1,
    TargetKind,
    TargetRefV1,
)
from storage.access_repository import AccessRepository
from storage.config import resolve_storage_settings

NOW = datetime(2026, 11, 22, 1, 0, tzinfo=timezone.utc)
TEAM = "team-test"
ACTOR = SubjectRefV1(kind=SubjectKind.USER, id="admin-1")


def _gitea_tool(**overrides) -> ProposedHttpToolV1:
    base = dict(
        tool_id="http:gitea",
        display_name="Gitea",
        description="Self-hosted Git forge.",
        hosts=("gitea.example.com",),
        routes=(
            HttpRouteV1(name="repos.list", method="GET", path="/api/v1/user/repos", level=AccessLevel.READ),
            HttpRouteV1(name="issues.create", method="POST", path="/api/v1/repos/{owner}/{repo}/issues", level=AccessLevel.WRITE),
        ),
        uses_credential=True,
        credential_injections=(
            CredentialInjectionV1(
                placement=InjectionPlacement.HEADER,
                name="Authorization",
                field="token",
                template="token {value}",
            ),
        ),
    )
    base.update(overrides)
    return ProposedHttpToolV1(**base)


def _gitea_change(**overrides) -> ProposedHttpToolChangeV1:
    tool = _gitea_tool()
    payload = tool.model_dump(mode="python")
    payload.update(overrides)
    return ProposedHttpToolChangeV1(**payload)


def _link(
    tool_id: str = "http:gitea",
    *,
    owner_kind: LinkOwnerKind = LinkOwnerKind.TEAM,
    owner_id: str = TEAM,
    purpose: LinkPurpose = LinkPurpose.ACCOUNT,
    injections: tuple[CredentialInjectionV1, ...] = (
        CredentialInjectionV1(
            placement=InjectionPlacement.HEADER,
            name="Authorization",
            field="token",
            template="token {value}",
        ),
    ),
    link_id: str = "link-1",
) -> AccountLinkV1:
    return AccountLinkV1(
        link_id=link_id,
        team_id=TEAM,
        tool_id=tool_id,
        owner_kind=owner_kind,
        owner_id=owner_id,
        purpose=purpose,
        credential_key=f"cred_{link_id}",
        injections=injections,
        created_by=ACTOR,
        created_at_utc=NOW,
    )


def _compiler(tmp_path: Path, instance: Path, *, links: list[AccountLinkV1] | None = None) -> tuple[ProposalCompiler, AccessRepository]:
    store = AccessRepository(
        resolve_storage_settings({"backend": "sqlite", "sqlite": {"path": str(tmp_path / "access.db")}})
    )
    for item in links or ():
        store.create_link(item)
    catalog = load_catalog(instance)
    compiler = ProposalCompiler(
        catalog=catalog,
        team_id=TEAM,
        holds=lambda _person, _target, _level: True,
        account_sharing=TeamAccountSharing(store, TEAM),
        instance_root=instance,
        links_for_tool=lambda tool_id: [
            link for link in store.list_links(TEAM, purpose=None) if link.tool_id == tool_id
        ],
    )
    return compiler, store


def _compile_change(
    tmp_path: Path,
    instance: Path,
    change: ProposedHttpToolChangeV1,
    *,
    links: list[AccountLinkV1] | None = None,
    account_links: tuple[ProposedAccountLinkV1, ...] = (),
    grants: tuple[ProposedGrantV1, ...] = (),
):
    compiler, store = _compiler(tmp_path, instance, links=links)
    proposal = AccessProposalV1(
        title="Update Gitea",
        reason="Add gate and update endpoints.",
        tool_changes=(change,),
        account_links=account_links,
        grants=grants,
    )
    pinned = with_tool_change_baselines(proposal, instance_root=instance, catalog=compiler.catalog)
    return compiler.compile(pinned, person=None, task_id="task-1"), store


def test_tool_change_hosts_added_flags_surviving_credentials_and_private_addresses(tmp_path: Path) -> None:
    instance = tmp_path / "instance"
    write_instance_tool(instance, _gitea_tool(
        gate_injections=(
            CredentialInjectionV1(placement=InjectionPlacement.HEADER, name="X-CF-Secret", field="cf_secret"),
        ),
    ))
    gate_link = _link(
        link_id="gate-1",
        purpose=LinkPurpose.GATE,
        injections=(CredentialInjectionV1(placement=InjectionPlacement.HEADER, name="X-CF-Secret", field="cf_secret"),),
    )
    links = [
        _link(link_id="team-1", owner_kind=LinkOwnerKind.TEAM, owner_id=TEAM),
        _link(link_id="alice-1", owner_kind=LinkOwnerKind.PERSON, owner_id="alice"),
        _link(link_id="bob-1", owner_kind=LinkOwnerKind.PERSON, owner_id="bob"),
        gate_link,
    ]
    change = _gitea_change(
        hosts=("gitea.example.com", "gitea-mirror.example.com", "10.0.0.5"),
        gate_injections=(
            CredentialInjectionV1(placement=InjectionPlacement.HEADER, name="X-CF-Secret", field="cf_secret"),
        ),
    )
    compiled, _ = _compile_change(tmp_path, instance, change, links=links)
    rows = {row.item_id: row for row in compiled.rows}

    assert "change-0" in rows
    mirror_row = rows["change-0-host-added-0"]
    private_row = rows["change-0-host-added-1"]
    assert set(mirror_row.flags) == {"new_host", "credential_to_new_host"}
    assert "gitea-mirror.example.com" in mirror_row.text
    assert set(private_row.flags) == {"new_host", "private_address", "credential_to_new_host"}
    assert "10.0.0.5" in private_row.text
    for host_row in (mirror_row, private_row):
        assert "the team's account" in host_row.text
        assert "2 people's accounts" in host_row.text
        assert "the team's gate credential" in host_row.text
        assert "without linking again" in host_row.text
    assert "change-0-relink" not in rows

    summary = proposal_summary(compiled.rows)
    assert summary.startswith("Access proposal: change 1 tool (includes ")
    assert "a new host" in summary
    assert "stored credentials sent to a new host" in summary
    assert "a private address" in summary


def test_tool_change_refuses_builtin_operator_unknown_and_changed_baseline(tmp_path: Path, caplog) -> None:
    instance = tmp_path / "instance"
    tools_dir = instance / "control" / "access" / "tools"
    tools_dir.mkdir(parents=True)
    # Operator hand-written file (not proposed-*.yaml).
    (tools_dir / "operator-forge.yaml").write_text(
        "tools:\n"
        "  - tool_id: http:operator_forge\n"
        "    display_name: Operator Forge\n"
        "    hosts: [forge.example.com]\n"
        "    account: none\n",
        encoding="utf-8",
    )
    write_instance_tool(instance, _gitea_tool())
    compiler, _ = _compiler(tmp_path, instance)
    caplog.set_level("WARNING")

    # 1. Built-in tool (http:github) refused.
    builtin_proposal = AccessProposalV1(
        title="Change GitHub",
        reason="Try to edit built-in",
        tool_changes=(
            ProposedHttpToolChangeV1(
                tool_id="http:github",
                display_name="GitHub",
                hosts=("api.github.com",),
                uses_credential=False,
            ),
        ),
    )
    with pytest.raises(ProposalRefused, match="built-in tool"):
        with_tool_change_baselines(builtin_proposal, instance_root=instance, catalog=compiler.catalog)
    assert "reason=builtin_tool" in caplog.text

    # 2. Operator hand-written file refused.
    operator_proposal = AccessProposalV1(
        title="Change operator forge",
        reason="Try to edit hand-written file",
        tool_changes=(
            ProposedHttpToolChangeV1(
                tool_id="http:operator_forge",
                display_name="Operator Forge",
                hosts=("forge.example.com", "forge2.example.com"),
                uses_credential=False,
            ),
        ),
    )
    with pytest.raises(ProposalRefused, match="operator-managed catalog file"):
        with_tool_change_baselines(operator_proposal, instance_root=instance, catalog=compiler.catalog)
    assert "reason=operator_managed_file" in caplog.text

    # 3. Unknown tool refused.
    unknown_proposal = AccessProposalV1(
        title="Change missing tool",
        reason="Does not exist",
        tool_changes=(
            ProposedHttpToolChangeV1(
                tool_id="http:missing",
                display_name="Missing",
                hosts=("missing.example.com",),
                uses_credential=False,
            ),
        ),
    )
    with pytest.raises(ProposalRefused, match="not in the tool catalog"):
        with_tool_change_baselines(unknown_proposal, instance_root=instance, catalog=compiler.catalog)
    assert "reason=unknown_tool" in caplog.text

    # 4. Caller-supplied previous_definition_digest is overwritten by with_tool_change_baselines.
    spoofed = AccessProposalV1(
        title="Add gate",
        reason="Add gate header",
        tool_changes=(
            _gitea_change(
                hosts=("gitea.example.com", "gitea2.example.com"),
                previous_definition_digest="0" * 64,
            ),
        ),
    )
    pinned = with_tool_change_baselines(spoofed, instance_root=instance, catalog=compiler.catalog)
    assert pinned.tool_changes[0].previous_definition_digest != "0" * 64

    # 5. Missing baseline digest refused by compiler.
    with pytest.raises(ProposalRefused, match="missing its baseline digest"):
        compiler.compile(
            AccessProposalV1(
                title="No baseline",
                reason="Missing baseline",
                tool_changes=(_gitea_change(hosts=("gitea.example.com", "gitea2.example.com")),),
            ),
            person=None,
            task_id="task-1",
        )

    # 6. File changed on disk after baseline pinned is refused by compiler.
    path = proposed_tool_path(instance, "http:gitea")
    path.write_text(path.read_text(encoding="utf-8") + "\n# external edit\n", encoding="utf-8")
    with pytest.raises(ProposalRefused, match="changed after the proposal was prepared"):
        compiler.compile(pinned, person=None, task_id="task-1")
    assert "reason=baseline_changed" in caplog.text


def _max_valid_host(prefix: str) -> str:
    """Build a valid 253-character ASCII host name with <=63-char labels."""

    label = "a" * 62
    candidate = f"{prefix}.{label}.{label}.{label}"
    tail_len = 253 - len(candidate) - 1
    assert 1 <= tail_len <= 63
    host = f"{candidate}.{'b' * tail_len}"
    assert len(host) == 253
    return host


@pytest.mark.parametrize(
    "bad_host",
    [
        "g\u0456tea.example.com",  # Cyrillic small letter i
        "gitea.ex\u0430mple.com",  # Cyrillic small letter a
        "b\u00fccher.example.com",  # Unicode IDN (must be punycode)
        "gitea\u200b.example.com",  # zero-width space
        "gitea\u200d.example.com",  # zero-width joiner
        "\u202egitea.example.com",  # RTL override
        "a" * 64 + ".example.com",  # label > 63 chars
        ("a" * 60 + ".") * 4 + "b" * 10,  # total > 253 chars (254 chars)
        "-gitea.example.com",
        "gitea-.example.com",
        "_gitea.example.com",
        "gitea_.example.com",
        "gitea..example.com",
        ".gitea.example.com",
        "gitea.example.com..",
        ".",
        "*.example.com",
        "gitea.example.com:8443",
        "gitea.example.com/api",
        "gitea .example.com",
        "",
    ],
)
def test_host_validation_rejects_homoglyphs_zero_width_and_invalid_names(bad_host: str) -> None:
    """F3: ProposedHttpToolV1, ProposedHttpToolChangeV1, and ToolDefinitionV1 allow only exact ASCII host names."""

    from pydantic import ValidationError

    from custom_messages.contracts.access_v2 import ToolDefinitionV1, ToolKind

    with pytest.raises(ValidationError):
        ProposedHttpToolV1(
            tool_id="http:gitea",
            display_name="Gitea",
            hosts=(bad_host,),
            uses_credential=False,
        )
    with pytest.raises(ValidationError):
        ProposedHttpToolChangeV1(
            tool_id="http:gitea",
            display_name="Gitea",
            hosts=(bad_host,),
            uses_credential=False,
        )
    with pytest.raises(ValidationError):
        ToolDefinitionV1(
            tool_id="http:gitea",
            kind=ToolKind.HTTP,
            display_name="Gitea",
            hosts=(bad_host,),
        )


def test_tool_change_removing_or_renaming_blocked_route_adds_widened_block_row_and_flag(tmp_path: Path) -> None:
    """F5 (R4): removing or renaming a route with an active one-operation block warns with block_widened."""

    from datetime import timedelta

    from access_control.stale_blocks import active_operation_blocks_for_tool
    from custom_messages.contracts.access_v2 import GrantKind, GrantLifetime, GrantV1

    instance = tmp_path / "instance"
    write_instance_tool(instance, _gitea_tool())
    store = AccessRepository(
        resolve_storage_settings({"backend": "sqlite", "sqlite": {"path": str(tmp_path / "access.db")}})
    )
    # Active block on the route being removed/renamed.
    widened = GrantV1(
        grant_id="blk-issues-create",
        team_id=TEAM,
        kind=GrantKind.BLOCK,
        subject=SubjectRefV1(kind=SubjectKind.AGENT_TYPE, id=f"{TEAM}/WebResearchAgent"),
        target=TargetRefV1(kind=TargetKind.OPERATION, id="http:gitea#route:issues.create"),
        level=AccessLevel.FULL,
        granted_by=ACTOR,
        created_at_utc=NOW,
    )
    # Active block on a route that stays (same name, only re-levelled) -> should NOT be flagged.
    kept = GrantV1(
        grant_id="blk-repos-list",
        team_id=TEAM,
        kind=GrantKind.BLOCK,
        subject=SubjectRefV1(kind=SubjectKind.AGENT_TYPE, id=f"{TEAM}/WebResearchAgent"),
        target=TargetRefV1(kind=TargetKind.OPERATION, id="http:gitea#route:repos.list"),
        level=AccessLevel.FULL,
        granted_by=ACTOR,
        created_at_utc=NOW,
    )
    # Expired block on the removed route -> should NOT be flagged.
    expired = GrantV1(
        grant_id="blk-expired",
        team_id=TEAM,
        kind=GrantKind.BLOCK,
        subject=SubjectRefV1(kind=SubjectKind.TEAM, id=TEAM),
        target=TargetRefV1(kind=TargetKind.OPERATION, id="http:gitea#route:issues.create"),
        level=AccessLevel.FULL,
        lifetime=GrantLifetime.UNTIL,
        expires_at_utc=NOW - timedelta(minutes=1),
        granted_by=ACTOR,
        created_at_utc=NOW - timedelta(hours=1),
    )
    for grant in (widened, kept, expired):
        store.create(grant)

    catalog = load_catalog(instance)
    compiler = ProposalCompiler(
        catalog=catalog,
        team_id=TEAM,
        holds=lambda _person, _target, _level: True,
        account_sharing=TeamAccountSharing(store, TEAM),
        instance_root=instance,
        blocks_for_tool=lambda tool_id: active_operation_blocks_for_tool(store, TEAM, tool_id, now=NOW),
    )
    # Rename issues.create -> issues.open, keep repos.list with higher level.
    change = _gitea_change(
        routes=(
            HttpRouteV1(name="repos.list", method="GET", path="/api/v1/user/repos", level=AccessLevel.WRITE),
            HttpRouteV1(
                name="issues.open",
                method="POST",
                path="/api/v1/repos/{owner}/{repo}/issues",
                level=AccessLevel.WRITE,
            ),
        ),
    )
    proposal = with_tool_change_baselines(
        AccessProposalV1(title="Rename issues route", reason="Match API naming.", tool_changes=(change,)),
        instance_root=instance,
        catalog=catalog,
    )
    compiled = compiler.compile(proposal, person=None, task_id="task-1")
    widened_rows = [row for row in compiled.rows if "block_widened" in row.flags]
    assert len(widened_rows) == 1
    row = widened_rows[0]
    assert row.item_id == "change-0-widened-block-0"
    assert row.flags == ("block_widened",)
    assert "blk-issues-create" in row.text
    assert "WebResearchAgent" in row.text
    assert "route:issues.create" in row.text
    assert "all of http:gitea" in row.text
    assert "blk-repos-list" not in row.text and "blk-expired" not in row.text

    summary = proposal_summary(compiled.rows)
    assert "change 1 tool" in summary
    assert "a restriction that will block a whole tool" in summary
