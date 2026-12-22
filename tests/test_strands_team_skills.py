from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from strands import AgentSkills, Skill
from strands.types.tools import ToolContext

from custom_agents.agent_runtime_state import (
    AgentStrandsRuntimeState,
    AgentTurnExecutionState,
)
from custom_agents.sdk.strands.skills import (
    PromptBoundedAgentSkills,
    build_skills_plugin,
    get_skills_fingerprint,
    refresh_skills_plugin,
    resolve_skill_sources,
)
from custom_agents.strands_team import (
    CONVERT_DOCUMENTS_TO_MARKDOWN_SKILL_DIR,
    HF_CLI_SKILL_DIR,
    LONG_HORIZON_PLAN_EXECUTION_SKILL_DIR,
    PUBLISHING_AND_USER_GUIDES_SKILL_DIR,
    RUNTIME_OPERATIONS_WORKFLOWS_SKILL_DIR,
    SECURE_CREDENTIAL_WORKFLOWS_SKILL_DIR,
    SHELL_EXECUTION_WORKFLOWS_SKILL_DIR,
    XURL_SKILL_DIR,
    build_agent_skill_directories,
    build_standard_skill_directories,
)
from tests.shared_test_doubles import LocalSkillAgent as _LocalSkillAgent




def test_standard_skill_directories_include_secure_credential_workflows_when_enabled() -> (
    None
):
    directories = build_standard_skill_directories(
        ["/tmp/custom-skill"], skills_enabled=True
    )

    assert directories == [
        "/tmp/custom-skill",
        str(XURL_SKILL_DIR),
        str(HF_CLI_SKILL_DIR),
        str(SECURE_CREDENTIAL_WORKFLOWS_SKILL_DIR),
        str(RUNTIME_OPERATIONS_WORKFLOWS_SKILL_DIR),
        str(SHELL_EXECUTION_WORKFLOWS_SKILL_DIR),
        str(CONVERT_DOCUMENTS_TO_MARKDOWN_SKILL_DIR),
        str(PUBLISHING_AND_USER_GUIDES_SKILL_DIR),
    ]
    assert (SECURE_CREDENTIAL_WORKFLOWS_SKILL_DIR / "SKILL.md").is_file()
    assert (RUNTIME_OPERATIONS_WORKFLOWS_SKILL_DIR / "SKILL.md").is_file()
    assert (SHELL_EXECUTION_WORKFLOWS_SKILL_DIR / "SKILL.md").is_file()
    assert (CONVERT_DOCUMENTS_TO_MARKDOWN_SKILL_DIR / "SKILL.md").is_file()
    assert (PUBLISHING_AND_USER_GUIDES_SKILL_DIR / "SKILL.md").is_file()


@pytest.mark.asyncio
async def test_external_long_horizon_skill_replaces_bundled_fallback(
    tmp_path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    external_root = tmp_path / "skills"
    external_skill_dir = external_root / "long-horizon-plan-execution"
    external_skill_dir.mkdir(parents=True)
    (external_skill_dir / "SKILL.md").write_text(
        "---\n"
        "name: long-horizon-plan-execution\n"
        "description: Canonical external objective workflow.\n"
        "---\n\n"
        "# Canonical external workflow\n",
        encoding="utf-8",
    )
    caplog.set_level("INFO", logger="custom_agents.sdk.strands.skills")

    sources = resolve_skill_sources(
        skills_dir=str(external_root),
        additional_skill_directories=[str(LONG_HORIZON_PLAN_EXECUTION_SKILL_DIR)],
    )
    plugin = build_skills_plugin(
        skills_dir=str(external_root),
        additional_skill_directories=[str(LONG_HORIZON_PLAN_EXECUTION_SKILL_DIR)],
        strict=True,
    )
    agent = _LocalSkillAgent()
    await plugin.init_agent(agent)  # type: ignore[arg-type]

    available = plugin.get_available_skills(agent)
    assert sources == [str(external_skill_dir.resolve())]
    assert len(available) == 1
    assert available[0].name == "long-horizon-plan-execution"
    assert available[0].path == external_skill_dir.resolve()
    assert "event=bundled_skill_shadowed" in caplog.text

    previous_fingerprint = get_skills_fingerprint(
        skills_dir=str(external_root),
        additional_skill_directories=[str(LONG_HORIZON_PLAN_EXECUTION_SKILL_DIR)],
    )
    (external_skill_dir / "SKILL.md").unlink()
    external_skill_dir.rmdir()
    current_fingerprint = refresh_skills_plugin(
        plugin,
        skills_dir=str(external_root),
        additional_skill_directories=[str(LONG_HORIZON_PLAN_EXECUTION_SKILL_DIR)],
        previous_fingerprint=previous_fingerprint,
    )
    await plugin.init_agent(agent)  # type: ignore[arg-type]

    available = plugin.get_available_skills(agent)
    assert current_fingerprint != previous_fingerprint
    assert len(available) == 1
    assert available[0].path == LONG_HORIZON_PLAN_EXECUTION_SKILL_DIR.resolve()


@pytest.mark.asyncio
async def test_standard_runtime_skills_load_through_strands_deferred_filesystem_path() -> (
    None
):
    directories = build_standard_skill_directories([], skills_enabled=True)
    plugin = AgentSkills(skills=directories, strict=True)
    agent = _LocalSkillAgent()

    await plugin.init_agent(agent)  # type: ignore[arg-type]

    assert {skill.name for skill in plugin.get_available_skills(agent)} == {
        "xurl",
        "hf-cli",
        "runtime-operations-workflows",
        "secure-credential-workflows",
        "shell-execution-workflows",
        "convert-documents-to-markdown",
        "publishing-and-user-guides",
    }


@pytest.mark.asyncio
async def test_a4_new_bundled_guidance_skills_activate_through_real_agent_skills_plugin() -> None:
    directories = build_agent_skill_directories(
        [],
        skills_enabled=True,
        named_agent_type="TeamArchitect",
    )
    plugin = PromptBoundedAgentSkills(skills=directories, strict=True)
    agent = _LocalSkillAgent()
    await plugin.init_agent(agent)  # type: ignore[arg-type]

    expected = {
        "publishing-and-user-guides": "## Generated Website Information Shapes",
        "team-settings-and-channels": "## Channel Configuration Guidance",
        "team-capabilities-and-integrations": "## External And Hosted MCP Servers",
        "scheduled-specialist-coverage": "## Authorizing And Configuring Recurring Specialist Jobs",
    }
    available = {skill.name for skill in plugin.get_available_skills(agent)}
    assert set(expected) <= available

    for skill_name, expected_heading in expected.items():
        context = ToolContext(
            tool_use={
                "toolUseId": f"skill-activate-{skill_name}",
                "name": "skills",
                "input": {"skill_name": skill_name},
            },
            agent=agent,  # type: ignore[arg-type]
            invocation_state={},
        )
        activated = await plugin.skills._tool_func(  # type: ignore[attr-defined]
            skill_name,
            context,
        )
        assert expected_heading in activated
        assert "Bundled instructions: complete" in activated


@pytest.mark.asyncio
async def test_bundled_runtime_skill_returns_complete_instructions_without_package_path() -> (
    None
):
    skill = Skill.from_file(RUNTIME_OPERATIONS_WORKFLOWS_SKILL_DIR, strict=True)
    plugin = PromptBoundedAgentSkills(skills=[skill], strict=True)
    agent = _LocalSkillAgent()
    await plugin.init_agent(agent)  # type: ignore[arg-type]

    prompt_xml = plugin._generate_skills_xml(agent)  # type: ignore[arg-type]
    activated = await plugin._format_skill_response(skill, agent.sandbox)

    assert "## Runtime Settings Changes" in activated
    assert "Bundled instructions: complete" in activated
    assert str(RUNTIME_OPERATIONS_WORKFLOWS_SKILL_DIR) not in activated
    assert str(RUNTIME_OPERATIONS_WORKFLOWS_SKILL_DIR) not in prompt_xml
    assert "do not read a package path with shell" in prompt_xml


@pytest.mark.asyncio
async def test_workspace_skill_keeps_its_model_visible_location(tmp_path) -> None:
    skill_dir = tmp_path / "workspace-skill"
    skill_dir.mkdir()
    (skill_dir / "SKILL.md").write_text(
        "---\nname: workspace-skill\ndescription: Workspace workflow.\n---\n\n# Workspace\n",
        encoding="utf-8",
    )
    skill = Skill.from_file(skill_dir, strict=True)
    plugin = PromptBoundedAgentSkills(skills=[skill], strict=True)
    agent = _LocalSkillAgent()
    await plugin.init_agent(agent)  # type: ignore[arg-type]

    prompt_xml = plugin._generate_skills_xml(agent)  # type: ignore[arg-type]
    activated = await plugin._format_skill_response(skill, agent.sandbox)

    assert str(skill_dir / "SKILL.md") in prompt_xml
    assert f"Location: {skill_dir / 'SKILL.md'}" in activated


@pytest.mark.asyncio
async def test_filesystem_skill_added_mid_invocation_is_immediately_activatable(
    tmp_path,
) -> None:
    plugin = build_skills_plugin(
        skills_dir=str(tmp_path),
        prompt_skill_description_limit=50,
        strict=True,
    )
    agent = _LocalSkillAgent()
    await plugin.init_agent(agent)  # type: ignore[arg-type]
    assert plugin.get_available_skills(agent) == []

    skill_dir = tmp_path / "prototype"
    skill_dir.mkdir()
    (skill_dir / "SKILL.md").write_text(
        "---\n"
        "name: prototype\n"
        "description: Build and review one interface prototype.\n"
        "---\n\n"
        "# Prototype workflow\n\n"
        "Create a focused prototype and validate its interaction flow.\n",
        encoding="utf-8",
    )
    refresh_skills_plugin(
        plugin,
        skills_dir=str(tmp_path),
        force=True,
    )

    context = ToolContext(
        tool_use={
            "toolUseId": "skill-use-immediate-after-install",
            "name": "skills",
            "input": {"skill_name": "prototype"},
        },
        agent=agent,  # type: ignore[arg-type]
        invocation_state={},
    )
    activated = await plugin.skills._tool_func(  # type: ignore[attr-defined]
        "prototype",
        context,
    )

    assert "# Prototype workflow" in activated
    assert "Skill 'prototype' not found" not in activated
    assert {skill.name for skill in plugin.get_available_skills(agent)} == {"prototype"}


@pytest.mark.asyncio
async def test_managed_skill_mutation_eagerly_reloads_the_agents_skills(
    tmp_path,
) -> None:
    for name in ("prototype", "runtime-operations"):
        skill_dir = tmp_path / name
        skill_dir.mkdir()
        (skill_dir / "SKILL.md").write_text(
            f"---\nname: {name}\ndescription: {name} workflow.\n---\n\n# {name}\n",
            encoding="utf-8",
        )
    plugin = build_skills_plugin(skills_dir=str(tmp_path), strict=True)
    sdk_agent = _LocalSkillAgent()
    await plugin.init_agent(sdk_agent)  # type: ignore[arg-type]

    (tmp_path / "prototype" / "SKILL.md").unlink()
    (tmp_path / "prototype").rmdir()
    refresh_skills_plugin(plugin, skills_dir=str(tmp_path), force=True)
    assert plugin.get_available_skills(sdk_agent) == []

    refreshed_state: list[bool] = []

    runtime = SimpleNamespace(
        strands_runtime=AgentStrandsRuntimeState(
            strands_agent=sdk_agent,
            skills_fingerprint=None,
        ),
        plugins=[plugin],
        refresh_self_agent_state=AsyncMock(
            side_effect=lambda: refreshed_state.append(True)
        ),
        team_id="team_skills",
        turn_execution=AgentTurnExecutionState(runtime_loop=object()),
        logger=__import__("logging").getLogger(__name__),
        id="agent_skills",
    )
    runtime.refresh_skills_plugins = lambda force=False: setattr(
        runtime.strands_runtime,
        "skills_fingerprint",
        refresh_skills_plugin(
            plugin,
            skills_dir=str(tmp_path),
            force=force,
            previous_fingerprint=runtime.strands_runtime.skills_fingerprint,
        ),
    )
    from custom_agents.team_skill_changes import reload_agent_skills

    await reload_agent_skills(runtime)

    assert {skill.name for skill in plugin.get_available_skills(sdk_agent)} == {
        "runtime-operations"
    }
    # The agent's own state is refreshed; the gateway reads the skills with agent.status.
    assert refreshed_state == [True]


def test_mcp_dockerfile_copy_layout_imports_skills_mcp(tmp_path) -> None:
    """Replaying mcp/Dockerfile COPY instructions allows importing and querying skills_mcp."""
    import shutil
    import subprocess
    import sys
    from pathlib import Path

    repo_root = Path(__file__).resolve().parents[1]
    dockerfile = (repo_root / "mcp" / "Dockerfile").read_text(encoding="utf-8")
    app = tmp_path / "app"
    app.mkdir()

    for raw_line in dockerfile.splitlines():
        line = raw_line.strip()
        if not line.startswith("COPY "):
            continue
        parts = line.split()[1:]
        dest_raw = parts[-1]
        srcs = parts[:-1]
        dest = app / dest_raw.lstrip("/") if dest_raw.startswith("/app/") else app / dest_raw
        if dest_raw.startswith("/app/"):
            dest = app / dest_raw.removeprefix("/app/")
        for src_rel in srcs:
            src = repo_root / src_rel
            assert src.exists(), f"mcp/Dockerfile COPY source missing: {src_rel}"
            if src.is_dir():
                shutil.copytree(src, dest, dirs_exist_ok=True)
            elif dest_raw.endswith("/") or dest_raw in (".", "./"):
                target_dir = app if dest_raw in (".", "./") else dest
                target_dir.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, target_dir / src.name)
            else:
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dest)

    skills_dir = str(app / ".skills")
    probe = (
        f"import sys; sys.path.insert(0, {str(app)!r}); "
        f"import skills_mcp; "
        f"meta = skills_mcp.list_skill_metadata(skills_dir={skills_dir!r}); "
        f"assert meta, 'no bundled skills found'; "
        f"detail = skills_mcp.describe_skill(meta[0]['name'], skills_dir={skills_dir!r}); "
        f"assert detail and detail.get('skill_name') == meta[0]['name']"
    )
    proc = subprocess.run(
        [sys.executable, "-I", "-c", probe],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"skills_mcp import replay failed:\n{proc.stderr}"


@pytest.mark.asyncio
async def test_bundled_skill_progressive_disclosure_lists_and_reads_references_on_demand() -> None:
    skill = Skill.from_file(RUNTIME_OPERATIONS_WORKFLOWS_SKILL_DIR, strict=True)
    plugin = PromptBoundedAgentSkills(skills=[skill], strict=True)
    agent = _LocalSkillAgent()
    await plugin.init_agent(agent)  # type: ignore[arg-type]

    context = ToolContext(
        tool_use={"toolUseId": "skill-prog-1", "name": "skills", "input": {"skill_name": skill.name}},
        agent=agent,  # type: ignore[arg-type]
        invocation_state={},
    )
    activated = await plugin.skills._tool_func(skill.name, context)  # type: ignore[attr-defined]
    assert len(activated) < 12_000, "activation must not inline every references/*.md body"
    assert "Available references" in activated
    assert "worker-pools.md" in activated
    assert "# Bundled Reference:" not in activated

    ref_text = await plugin.skills._tool_func(skill.name, context, "worker-pools")  # type: ignore[attr-defined]
    assert "worker-pools.md" in ref_text
    assert str(RUNTIME_OPERATIONS_WORKFLOWS_SKILL_DIR) not in ref_text
    assert "Bundled reference: complete" in ref_text

    traversal = await plugin.skills._tool_func(skill.name, context, "../SKILL.md")  # type: ignore[attr-defined]
    assert "Invalid reference name" in traversal

