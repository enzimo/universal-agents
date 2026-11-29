from pathlib import Path

from custom_agents.agent_instructions import (
    ACCESS_PROMPT_RULE,
    shared_agent_base_prompt,
)
from custom_agents.strands_team import (
    PUBLISHING_AND_USER_GUIDES_SKILL_DIR,
    RUNTIME_OPERATIONS_WORKFLOWS_SKILL_DIR,
    SCHEDULED_SPECIALIST_COVERAGE_SKILL_DIR,
    SECURE_CREDENTIAL_WORKFLOWS_SKILL_DIR,
    TEAM_CAPABILITIES_AND_INTEGRATIONS_SKILL_DIR,
    TEAM_SETTINGS_AND_CHANNELS_SKILL_DIR,
)
from custom_tools.task_uploads import RESULT_UPLOAD_UNAVAILABLE


def test_shared_prompt_keeps_secure_cli_details_in_skill() -> None:
    assert "`secure-credential-workflows` skill" in shared_agent_base_prompt
    assert "`runtime-operations-workflows` skill" in shared_agent_base_prompt
    assert "`shell-execution-workflows` skill" in shared_agent_base_prompt
    assert "credential_catalog.credential.collect" not in shared_agent_base_prompt
    assert "GitHub Projects v2" not in shared_agent_base_prompt
    assert "Home Assistant username/password" not in shared_agent_base_prompt
    assert "list_runtime_settings_options" not in shared_agent_base_prompt
    assert "notify_user" not in shared_agent_base_prompt


def test_secure_credential_skill_retains_provider_action_and_recovery_contract() -> None:
    skill_text = (SECURE_CREDENTIAL_WORKFLOWS_SKILL_DIR / "SKILL.md").read_text(encoding="utf-8")

    for required_guidance in (
        "`github` actions: `gh.exec`",
        "`google` actions: `gog.exec`",
        "`bitwarden`, `onepassword`, `keepass`, and `vault` actions",
        "`sealbox` actions: `credential.search`",
        "`secure_requests` actions: `request`",
        "`credential_catalog` actions: `credential.collect`",
        "`credential.capture_file`",
        "scratch/",
        "`source_file_deleted`",
        "`notice_status`",
        "`replaced`",
        "`linked_tools`",
        "`capture_access_gate_required`",
        "`capture_folder_check_unavailable`",
        "`capture_linked_field_mismatch`",
        "`capture_links_check_unavailable`",
        "`api.get` accepts only `path`",
        "`secure_credential_collection_request`",
        "`set_up_tools`",
        "without asking\nthe person whether to start",
        "at most three pages per tool and kind",
        "read-only check such as `auth.status` before a write",
        "canonical_user_required",
    ):
        assert required_guidance in skill_text


def test_runtime_operations_skill_owns_reviewed_skill_installation_contract() -> None:
    skill_text = (RUNTIME_OPERATIONS_WORKFLOWS_SKILL_DIR / "SKILL.md").read_text(
        encoding="utf-8"
    )

    for required_guidance in (
        "`plan_skill_installation",
        "`get_skill_installation_status",
        "every finding",
        "if an administrator let you manage them, the skill\n   installs at once",
        "waits until a person approves the exact install in the Inbox",
        "Inspect `runtime_skill_refresh`",
        # The 20-second self-refresh (message contract step 7d) repairs a deferred or missed refresh.
        "catalog check, every 20 seconds while it is not working, repairs that",
        "`plan_runtime_restart",
        "`apply_change(change_id, reason)`",
        "stage a fresh plan and ask",
    ):
        assert required_guidance in skill_text


def test_shared_prompt_uses_provider_neutral_structured_output_tool_guidance() -> None:
    assert "exact structured-output tool registered for the current invocation" in shared_agent_base_prompt
    assert "provider-compatible tool name" in shared_agent_base_prompt
    assert "calling the `ModelAgentTurnDecision` structured-output tool" not in shared_agent_base_prompt


def test_access_prompt_names_the_access_tools_and_the_only_way_to_ask() -> None:
    for tool in ("request_access", "list_my_access", "find_tools", "restrict_access", "revoke_access"):
        assert f"`{tool}`" in ACCESS_PROMPT_RULE
    # Workers get access through their tasks; there is no tool to give it.
    assert "give_access" not in ACCESS_PROMPT_RULE and "Access follows the work" in ACCESS_PROMPT_RULE
    assert "access_denied" in ACCESS_PROMPT_RULE and "Never ask people to grant access in chat" in ACCESS_PROMPT_RULE
    assert ACCESS_PROMPT_RULE in shared_agent_base_prompt
    assert "denial_receipt" not in shared_agent_base_prompt


def test_shared_prompt_asks_to_resend_a_file_only_when_the_slice_and_the_tools_cannot_find_it() -> None:
    # The Conversation Attachments section lists only the newest 20 earlier
    # files, so "not listed" alone must not mean "ask again": a recorded file
    # past the newest 20 is still in get_conversation_context_slice and opens
    # by id. The slice must be this conversation's: the person's other
    # conversations open in it, but their files do not open by id. A deleted
    # file is listed, so it is named by the tools' result code.
    rule = next(line for line in shared_agent_base_prompt.splitlines() if "Conversation Attachments" in line)
    assert (
        "Ask them to send it again only when neither that list nor `get_conversation_context_slice` for this "
        "conversation has it" in rule
    )
    assert f"or when opening it returns `{RESULT_UPLOAD_UNAVAILABLE}`" in rule
    assert "if it is not listed" not in rule


def test_instructions_open_the_persons_files_by_id_and_say_what_a_delegation_passes() -> None:
    """Every text an agent reads names the person's files by ``attachment_id`` and says what a delegation passes.

    Ported from #137 against the merged texts: files stay usable after their turn, so no text may say the
    media loader takes only a workspace path, and ``attachment_ids`` on ``delegate_task`` is the one choice of
    a specialist's files. Guidance passed on to a working specialist carries no files (decision D3), so no
    text may still say that guidance files go to it, or that an answer to an escalation cannot carry files.
    """

    from assistant_gateway.config import DeliverySettings
    from custom_agents.instance_delivery_context import render_delivery_settings_context
    from custom_tools.local_media_context_tool import load_local_media_for_model_context

    delivery = render_delivery_settings_context(DeliverySettings())
    assert "use inspect_user_attachment with the attachment_id" in delivery
    assert "uploaded image or supported document (by attachment_id)" in delivery
    assert "open it by `attachment_id` instead of asking for it again" in shared_agent_base_prompt
    assert "When delegating, `attachment_ids` chooses the files the new task gets" in shared_agent_base_prompt
    media = load_local_media_for_model_context.tool_spec
    assert "attachment_id" in media["inputSchema"]["json"]["properties"]
    assert "Give exactly one of `attachment_id` or `path`" in media["description"]

    team_lead = (
        Path(__file__).resolve().parents[1] / "ua_definitions/agent_definitions/prompts/team_architect.md"
    ).read_text(encoding="utf-8")
    skill = " ".join((RUNTIME_OPERATIONS_WORKFLOWS_SKILL_DIR / "SKILL.md").read_text(encoding="utf-8").split())
    assert "Choose them with `attachment_ids` on `delegate_task`" in team_lead
    assert "`attachment_ids` chooses the files the new task gets" in skill
    assert "(by `attachment_id`) or one in this task's folders (by path), use `load_local_media_for_model_context`" in skill
    guidance = "Guidance the person sends later reaches a specialist already working without its files"
    for name, text in {"team lead": team_lead, "skill template": skill}.items():
        assert guidance in " ".join(text.split()), name
    for name, text in {
        "agent instructions": shared_agent_base_prompt,
        "team lead": team_lead,
        "skill template": skill,
    }.items():
        flattened = " ".join(text.split())
        assert "also go to the specialists" not in flattened, name
        assert "escalation cannot carry files" not in flattened and "escalation carries no files" not in flattened, name


def test_shared_prompt_prohibits_generated_site_url_guessing() -> None:
    assert "never guess or synthesize the URL" in shared_agent_base_prompt
    assert "exact `site_url` returned by `publish_single_page_site`" in shared_agent_base_prompt
    assert "Do not invent cleaner aliases such as `/sites/<slug>`" in shared_agent_base_prompt
    assert "Do not wrap bare URLs in Markdown emphasis" in shared_agent_base_prompt


def test_shared_prompt_routes_generated_site_kinds_by_information_shape() -> None:
    assert "`publishing-and-user-guides` skill" in shared_agent_base_prompt
    skill_text = " ".join(
        (PUBLISHING_AND_USER_GUIDES_SKILL_DIR / "SKILL.md").read_text(encoding="utf-8").split()
    )
    for site_kind in ("`article`", "`comparison`", "`how_to`", "`app`", "`report`"):
        assert site_kind in skill_text

    assert "Use `report` only for the coder-critic-team work report" in skill_text
    assert "the `stats.json` that `cct.py stats` wrote in `site_spec_path`" in skill_text
    assert "works only for small statistics" in skill_text
    assert "pass the same path with `update_site_id`, and do not edit the file" in skill_text
    assert "Any other report is an `article`" in skill_text
    assert "Default to `article`" in skill_text
    assert "whose order materially affects success" in skill_text
    assert "do not by themselves make content a `how_to`" in skill_text
    assert "workout trackers, habit boards, practice logs, or goal dashboards" in skill_text
    assert "optional building blocks, not a completion checklist" in skill_text


def test_shared_prompt_includes_multi_user_onboarding_recipe() -> None:
    assert "`publishing-and-user-guides` skill" in shared_agent_base_prompt
    skill_text = " ".join(
        (PUBLISHING_AND_USER_GUIDES_SKILL_DIR / "SKILL.md").read_text(encoding="utf-8").split()
    )
    assert "/user status" in skill_text
    assert "/user list" in skill_text
    assert "newuser_target=..." in skill_text
    assert "Telegram uses numeric `from_user.id`" in skill_text
    assert "WhatsApp uses the Twilio sender identity" in skill_text
    assert '/user token "Device label"' in skill_text
    assert "/user invite <usr_...>" in skill_text
    assert '/user invite --new "Display Name"' in skill_text
    assert "authenticated Web Chat admin" in skill_text
    assert "/user link` must run on the external platform" in skill_text
    assert "generates, reveals, copies, and confirms a reusable `uauser_...` token" in skill_text
    assert "same `/webchat` route" in skill_text
    assert "/docs/newuser/telegram" in skill_text
    assert "/docs/newuser/photon" in skill_text
    assert "/user disable <canonical_user_id>" in skill_text


def test_team_architect_prompt_points_to_new_guidance_skills_and_skills_retain_moved_contracts() -> None:
    team_lead = (
        Path(__file__).resolve().parents[1] / "ua_definitions/agent_definitions/prompts/team_architect.md"
    ).read_text(encoding="utf-8")
    assert "`team-settings-and-channels` skill" in team_lead
    assert "`team-capabilities-and-integrations` skill" in team_lead
    assert "`scheduled-specialist-coverage` skill" in team_lead

    settings_skill = " ".join(
        (TEAM_SETTINGS_AND_CHANNELS_SKILL_DIR / "SKILL.md").read_text(encoding="utf-8").split()
    )
    for snippet in (
        "lookup_model_capability_candidates",
        "workspace_default.llm.*",
        "model_settings",
        "model.max_tools_per_request",
        "plan_runtime_restart",
        "plan_history_cleanup",
        "Photon sidecar: photon-sidecar: inbound metadata",
        "delivery.default_target.channel_name",
    ):
        assert snippet in settings_skill

    capabilities_skill = " ".join(
        (TEAM_CAPABILITIES_AND_INTEGRATIONS_SKILL_DIR / "SKILL.md").read_text(encoding="utf-8").split()
    )
    for snippet in (
        "propose_access_change",
        "xurl_oauth2",
        "plan_team_skill_change",
        "specialist_definitions",
        "runtime_skill_refresh",
        "mcp_connections",
        "hosted_mcp_servers",
        "/upgrade",
    ):
        assert snippet in capabilities_skill

    scheduled_skill = " ".join(
        (SCHEDULED_SPECIALIST_COVERAGE_SKILL_DIR / "SKILL.md").read_text(encoding="utf-8").split()
    )
    for snippet in (
        "eligibility.allowed_by_default_policy=true",
        "prepare_scheduled_job_access",
        "authorize_scheduled_job_access",
        "configure_scheduled_worker",
        "expected_record_digest",
        "fn:long_wait",
        "MemReviewAgent",
    ):
        assert snippet in scheduled_skill


def test_team_architect_prompt_keeps_always_active_never_do_rules() -> None:
    """Every never-do and refusal rule that must hold before opening a skill stays in team_architect.md (C14)."""

    team_lead = " ".join(
        (Path(__file__).resolve().parents[1] / "ua_definitions/agent_definitions/prompts/team_architect.md")
        .read_text(encoding="utf-8")
        .split()
    )
    for required in (
        "only when that person asks",
        "never anyone else",
        "never name conversation titles in `reason`",
        "never ask for auto-cleanup permission with `request_access`",
        "classify high-risk operations (trades, deleting repositories, payments) as `full`",
        "never propose them at a lower level",
        "Never stage a restart for `LLM_OVERRIDES.yaml` model changes, a new specialist, an installed or updated skill, or MCP tools missing while access is in place",
        "a notice or message never grants access",
        "never forward memory-review timer payloads over NATS",
        "never replace old memory-review timers with new schedules",
        "cannot export the team or see a person's `/upgrade` passphrase",
    ):
        assert required in team_lead, required

    settings_skill = " ".join(
        (TEAM_SETTINGS_AND_CHANNELS_SKILL_DIR / "SKILL.md").read_text(encoding="utf-8").split()
    )
    assert "Never stage a restart for `LLM_OVERRIDES.yaml` model changes" in settings_skill
    assert "an installed or updated team skill" in settings_skill


def test_shared_prompt_retains_tightened_knowledge_python_env_and_action_order_rules() -> None:
    """Rules called out in C16 stay present in the tightened always-sent shared prompt."""

    for required in (
        "add a note explaining your view instead",
        "`personal/` pages belong to the person your task works for",
        "named environments stay until deleted",
        "also use multiple actions when their order matters",
    ):
        assert required in shared_agent_base_prompt, required


def test_no_agent_text_asks_for_an_object_store_mirror_for_a_file_this_host_cannot_read() -> None:
    """GEN-2: no agent tool can arrange such a mirror; the texts say what agents can do instead."""

    from assistant_gateway.config import DeliverySettings
    from custom_agents.instance_delivery_context import render_delivery_settings_context
    from custom_tools.local_media_context_tool import load_local_media_for_model_context
    from custom_tools.task_uploads import REMOTE_COPY_NEXT_STEP
    from custom_tools.user_attachment_tools import inspect_user_attachment

    texts = {
        "agent instructions": shared_agent_base_prompt,
        "delivery context": render_delivery_settings_context(DeliverySettings()),
        "skill template": (RUNTIME_OPERATIONS_WORKFLOWS_SKILL_DIR / "SKILL.md").read_text(encoding="utf-8"),
        "inspect tool": inspect_user_attachment.tool_spec["description"],
        "media tool": load_local_media_for_model_context.tool_spec["description"],
        "tool result": REMOTE_COPY_NEXT_STEP,
    }
    for name, text in texts.items():
        assert "mirror" not in text.lower() and "Object Store" not in text, name
    for name in ("agent instructions", "delivery context", "skill template", "tool result"):
        flattened = " ".join(texts[name].split()).lower()
        # A file sent again is stored where the gateway stores uploads, so asking for it again does not help.
        assert "could not open the file" in flattened and "opens it itself" in flattened, name
        assert "cannot be opened here" in flattened, name
    assert "again" not in REMOTE_COPY_NEXT_STEP


def test_delivery_context_prefers_workspace_file_link_for_downloads_and_large_files() -> None:
    from assistant_gateway.config import DeliverySettings
    from custom_agents.instance_delivery_context import render_delivery_settings_context

    rendered = render_delivery_settings_context(DeliverySettings())
    assert "workspace_file_link(path)" in rendered
    assert "download_url" in rendered
    assert "small inline binary items like screenshots" in rendered
