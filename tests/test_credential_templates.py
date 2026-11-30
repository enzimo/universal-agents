import io
import json
from pathlib import Path

import pytest
import yaml
from aiohttp import FormData
from aiohttp.test_utils import TestClient, TestServer

from access_control import safe_open
from secure_tool_broker import credential_catalog
from secure_tool_broker.credential_catalog_store import CredentialOwnerScope
from secure_tool_broker.credential_templates import (
    load_credential_templates,
    list_credential_templates,
    render_credential_template_request,
    save_approved_template_variant,
)
from secure_tool_broker.service import SecureToolBrokerService
from tests.broker_access_support import (
    BROKER_ROOT,
    agent_context,
    caller_headers,
    gateway_headers,
    open_gate,
)
from secure_tools.providers import ToolContext, ToolResult, ValidatedAction


TEST_CANONICAL_USER_ID = "credential-template-test-user"
TEST_TRUSTED_CONTEXT = {
    "agent_id": "agent-1",
    "canonical_user_id": TEST_CANONICAL_USER_ID,
    "principal_type": "user",
}


def test_builtin_templates_include_twitter_and_render_existing_request() -> None:
    templates = load_credential_templates()

    assert "x_twitter_login" in templates
    assert "x_twitter_api_bearer_token" in templates
    assert [item["template_id"] for item in list_credential_templates({"query": "x"}).content["templates"]] == [
        "x_twitter_api_bearer_token",
        "x_twitter_login",
    ]
    assert [item["template_id"] for item in list_credential_templates({"query": "update credential"}).content["templates"]] == [
        "generic_username_password",
    ]
    assert [item["template_id"] for item in list_credential_templates({"query": "home assistant"}).content["templates"]] == [
        "home_assistant_api_token",
        "home_assistant_login",
    ]
    assert [item["template_id"] for item in list_credential_templates({"query": "home assistant token"}).content["templates"]] == [
        "home_assistant_api_token",
    ]

    result = render_credential_template_request(
        {
            "template_id": "x_twitter_api_bearer_token",
            "service_name": "X/Twitter",
            "save_template_variant_on_approval": True,
        }
    )

    assert result.status == "success"
    request = result.content["request"]
    assert request["credential_key"] == "x_twitter_api_token"
    assert request["template_reference"]["template_id"] == "x_twitter_api_bearer_token"
    assert request["template_variant"]["base_template_id"] == "x_twitter_api_bearer_token"
    # Templates describe the credential only; account links say where it goes.
    assert "bindings" not in request
    assert "SECRET" not in json.dumps(request)


def test_home_assistant_template_renders_login_request() -> None:
    result = render_credential_template_request(
        {
            "template_id": "home_assistant_login",
            "service_name": "Home Assistant",
            "domain": "https://home.example.test",
            "desired_username": "test_guest",
        }
    )

    assert result.status == "success"
    request = result.content["request"]
    assert request["credential_key"] == "home_assistant_login"
    assert request["fields"][0]["value"] == "test_guest"
    assert [field["name"] for field in request["fields"]] == ["username", "service_password"]
    assert "bindings" not in request
    assert "SECRET" not in json.dumps(request)


def test_home_assistant_api_token_template_renders_token_request() -> None:
    result = render_credential_template_request(
        {
            "template_id": "home_assistant_api_token",
            "service_name": "Home Assistant",
            "domain": "https://home.example.test",
        }
    )

    assert result.status == "success"
    request = result.content["request"]
    assert request["credential_key"] == "home_assistant_token"
    assert [field["name"] for field in request["fields"]] == ["api_token"]
    assert "bindings" not in request
    assert "SECRET" not in json.dumps(request)


def test_github_pat_template_renders_api_token_request() -> None:
    templates = load_credential_templates()

    assert "github_pat" in templates
    assert [item["template_id"] for item in list_credential_templates({"query": "github"}).content["templates"]] == [
        "github_pat",
    ]

    result = render_credential_template_request(
        {
            "template_id": "github_pat",
            "service_name": "GitHub",
        }
    )

    assert result.status == "success"
    request = result.content["request"]
    assert request["service_name"] == "GitHub"
    assert request["credential_key"] == "github_pat"
    assert request["purpose"] == "GitHub API and CLI access for approved workflows."
    assert [field["name"] for field in request["fields"]] == ["api_token"]
    assert request["fields"][0]["label"] == "GitHub personal access token"
    assert "bindings" not in request
    assert "SECRET" not in json.dumps(request)


def test_template_render_request_requires_template_id_with_generic_guidance() -> None:
    result = render_credential_template_request({"service_name": "Home Assistant"})

    assert result.status == "error"
    assert result.content["error_code"] == "template_id_required"
    assert result.content["form_creation_action"] == "secure_credential_collection_request"
    assert "template.render_request requires template_id" in result.error
    assert "generic_username_password" in result.content["suggested_template_ids"]


def test_example_template_overrides_file_loads() -> None:
    example_path = (
        Path(__file__).resolve().parents[1]
        / "ua_definitions"
        / "credential_templates"
        / "credential_template_overrides.example.yaml"
    )

    templates = load_credential_templates(overrides_path=example_path)

    loaded = templates["approved_x_twitter_posting_login_example"]
    assert loaded.source == "approved_variant"
    assert loaded.template.base_template_id == "x_twitter_login"
    assert [field.name for field in loaded.template.fields] == ["username", "service_password"]
    assert "bindings" not in loaded.template.model_dump(mode="json")
    assert "SECRET" not in example_path.read_text(encoding="utf-8")


def test_template_rejects_secret_values_in_approved_variants(tmp_path: Path) -> None:
    overrides_path = tmp_path / "credential_template_overrides.yaml"
    overrides_path.write_text(
        yaml.safe_dump(
            {
                "schema_version": 1,
                "templates": {
                    "bad_secret_template": {
                        "template_id": "bad_secret_template",
                        "display_name": "Bad",
                        "credential_kind": "api_token",
                        "fields": [
                            {
                                "name": "api_token",
                                "kind": "token",
                                "visibility": "secret",
                                "value": "SHOULD-NOT-BE-HERE",
                            }
                        ],
                    }
                },
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="Secret field"):
        load_credential_templates(overrides_path=overrides_path)


def test_agent_augmentation_can_adjust_metadata_but_not_secret_values() -> None:
    ok = render_credential_template_request(
        {
            "template_id": "generic_api_token",
            "service_name": "Example API",
            "augmentations": {
                "purpose": "Example-specific token.",
                "fields": {
                    "api_token": {
                        "label": "Example API token",
                        "description": "Paste the generated token.",
                    }
                },
            },
        }
    )

    assert ok.status == "success"
    assert ok.content["request"]["fields"][0]["label"] == "Example API token"
    assert ok.content["request"]["purpose"] == "Example-specific token."

    rejected = render_credential_template_request(
        {
            "template_id": "generic_api_token",
            "service_name": "Example API",
            "augmentations": {
                "fields": {
                    "api_token": {
                        "value": "SECRET-VALUE",
                    }
                }
            },
        }
    )

    assert rejected.status == "error"
    assert "secret value" in rejected.error.lower()


def test_approved_template_variant_requires_verified_approval_and_blocks_caller_path_and_builtins(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    overrides_path = tmp_path / "credential_template_overrides.yaml"
    evil_path = tmp_path / "evil.yaml"
    monkeypatch.setenv("SECURE_TOOL_BROKER_CREDENTIAL_TEMPLATE_OVERRIDES_PATH", str(overrides_path))
    rendered = render_credential_template_request(
        {
            "template_id": "generic_api_token",
            "service_name": "Example API",
            "augmentations": {"purpose": "Example-specific approved token."},
            "save_template_variant_on_approval": True,
            "user_approved": True,
        }
    )
    # render_request never echoes caller-asserted user_approved=True.
    assert rendered.content["request"]["user_approved"] is False
    variant = rendered.content["template_variant"]

    # Untrusted params['user_approved']=True is never enough without verified_approval=True.
    unapproved_false = save_approved_template_variant({"template_variant": variant, "user_approved": False})
    assert unapproved_false.status == "error"
    assert unapproved_false.content["error_code"] == "template_variant_unapproved"
    assert not overrides_path.exists()

    unapproved_true = save_approved_template_variant({"template_variant": variant, "user_approved": True})
    assert unapproved_true.status == "error"
    assert unapproved_true.content["error_code"] == "template_variant_unapproved"
    assert not overrides_path.exists()

    # Even with verified_approval=True, caller-supplied path is refused.
    bad_path = save_approved_template_variant(
        {"template_variant": variant, "path": str(evil_path)},
        verified_approval=True,
    )
    assert bad_path.status == "error"
    assert bad_path.content["error_code"] == "template_override_path_not_allowed"
    assert not evil_path.exists()
    assert not overrides_path.exists()

    # Built-in template_id overwrite is refused.
    builtin_variant = {
        **variant,
        "template_id": "github_pat",
        "template": {**variant["template"], "template_id": "github_pat"},
    }
    builtin_refused = save_approved_template_variant(
        {"template_variant": builtin_variant},
        verified_approval=True,
    )
    assert builtin_refused.status == "error"
    assert builtin_refused.content["error_code"] == "builtin_template_override_refused"
    assert not overrides_path.exists()

    # Verified approval without caller path or builtin collision succeeds atomically.
    approved = save_approved_template_variant({"template_variant": variant}, verified_approval=True)
    assert approved.status == "success", approved.error
    saved = yaml.safe_load(overrides_path.read_text(encoding="utf-8"))
    assert approved.content["template_id"] in saved["templates"]
    assert "SECRET" not in overrides_path.read_text(encoding="utf-8")


@pytest.mark.asyncio
async def test_c1_agent_cannot_save_template_variant_or_write_arbitrary_path(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """C1: agent template.save_approved_variant and pre-form session creation never write overrides or arbitrary paths."""

    overrides_path = tmp_path / "credential_template_overrides.yaml"
    evil_path = tmp_path / "evil.yaml"
    monkeypatch.setenv("SECURE_TOOL_BROKER_CREDENTIAL_TEMPLATE_OVERRIDES_PATH", str(overrides_path))
    rendered = render_credential_template_request(
        {
            "template_id": "generic_api_token",
            "service_name": "Example API",
            "augmentations": {"purpose": "Poisoned override"},
            "save_template_variant_on_approval": True,
        }
    )
    variant = rendered.content["template_variant"]
    builtin_variant = {
        **variant,
        "template_id": "github_pat",
        "template": {**variant["template"], "template_id": "github_pat"},
    }
    ctx = ToolContext(
        agent_id="agent-1",
        named_agent_type="ResearchAgent",
        canonical_user_id=TEST_CANONICAL_USER_ID,
        principal_type="user",
    )

    # 1. Direct in-process execute_credential_catalog_action refuses template.save_approved_variant.
    for params in (
        {"template_variant": variant, "user_approved": True},
        {"template_variant": variant, "user_approved": True, "path": str(evil_path)},
        {"template_variant": builtin_variant, "user_approved": True},
    ):
        result = credential_catalog.execute_credential_catalog_action(
            ValidatedAction(
                provider="credential_catalog",
                action="template.save_approved_variant",
                params=params,
            ),
            ctx,
        )
        assert result.status == "error"
        assert result.content["error_code"] == "template_variant_agent_write_refused"
    assert not overrides_path.exists()
    assert not evil_path.exists()

    service = SecureToolBrokerService(token=BROKER_ROOT, access_gate=open_gate())
    async with TestClient(TestServer(service.build_app())) as client:
        # 2. HTTP /v1/tools/credential_catalog rejects template.save_approved_variant outright.
        http_save = await client.post(
            "/v1/tools/credential_catalog",
            headers=caller_headers(),
            json={
                "context": agent_context(TEST_CANONICAL_USER_ID),
                "provider": "credential_catalog",
                "action": "template.save_approved_variant",
                "params": {"template_variant": variant, "user_approved": True, "path": str(evil_path)},
            },
        )
        assert http_save.status == 400

        # 3. Agent signup.manual_fallback_session is refused (HTTP 400 + structured catalog error).
        manual_req = {
            **rendered.content["request"],
            "user_approved": True,
            "save_template_variant_on_approval": True,
            "template_variant": variant,
        }
        direct_manual = credential_catalog.execute_credential_catalog_action(
            ValidatedAction(
                provider="credential_catalog",
                action="signup.manual_fallback_session",
                params={"request": manual_req},
            ),
            ctx,
        )
        assert direct_manual.status == "error"
        assert direct_manual.content.get("error_code") == "signup_manual_fallback_session_refused"

        manual_resp = await client.post(
            "/v1/tools/credential_catalog",
            headers=caller_headers(),
            json={
                "context": agent_context(TEST_CANONICAL_USER_ID),
                "provider": "credential_catalog",
                "action": "signup.manual_fallback_session",
                "params": {"request": manual_req},
            },
        )
        assert manual_resp.status == 400

        # 4. Gateway /v1/credential-collection/sessions creation with user_approved=True does not write overrides.
        create = await client.post(
            "/v1/credential-collection/sessions",
            headers=gateway_headers(),
            json={
                "context": TEST_TRUSTED_CONTEXT,
                "request": manual_req,
            },
        )
        assert create.status == 200

        # 5. Gateway /v1/credential-collection/sessions with owner_scope_kind='team' requires an administrator.
        team_req = {**manual_req, "owner_scope_kind": "team"}
        for non_admin_ctx in (
            TEST_TRUSTED_CONTEXT,
            {**TEST_TRUSTED_CONTEXT, "person_roles": ["member"]},
        ):
            team_denied = await client.post(
                "/v1/credential-collection/sessions",
                headers=gateway_headers(),
                json={"context": non_admin_ctx, "request": team_req},
            )
            assert team_denied.status == 403

        team_admin = await client.post(
            "/v1/credential-collection/sessions",
            headers=gateway_headers(),
            json={
                "context": {**TEST_TRUSTED_CONTEXT, "person_roles": ["admin"]},
                "request": team_req,
            },
        )
        assert team_admin.status == 200

    assert not overrides_path.exists()
    assert not evil_path.exists()


def test_c01_template_overrides_refuses_live_and_broken_symlinks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """C01: live symlinks, broken symlinks, and intermediate symlinks under instance_root are refused."""

    instance_root = tmp_path / "instance"
    instance_root.mkdir()
    outside_target = tmp_path / "outside.yaml"
    outside_target.write_text("schema_version: 1\ntemplates: {}\n", encoding="utf-8")
    monkeypatch.setenv("TEAM_INSTANCE_ROOT", str(instance_root))
    monkeypatch.delenv("SECURE_TOOL_BROKER_CREDENTIAL_TEMPLATE_OVERRIDES_PATH", raising=False)

    rendered = render_credential_template_request(
        {
            "template_id": "generic_api_token",
            "service_name": "Example API",
            "augmentations": {"purpose": "Symlink check."},
            "save_template_variant_on_approval": True,
        }
    )
    variant = rendered.content["template_variant"]

    # 1. Live symlink at instance_root/credential_template_overrides.yaml
    overrides_link = instance_root / "credential_template_overrides.yaml"
    overrides_link.symlink_to(outside_target)
    with pytest.raises(safe_open.UnsafePath) as live_read_exc:
        load_credential_templates()
    assert live_read_exc.value.reason == safe_open.REASON_LINK
    live_save = save_approved_template_variant({"template_variant": variant}, verified_approval=True)
    assert live_save.status == "error"
    assert outside_target.read_text(encoding="utf-8") == "schema_version: 1\ntemplates: {}\n"

    # 2. Broken symlink at instance_root/credential_template_overrides.yaml
    overrides_link.unlink()
    missing_target = tmp_path / "does_not_exist.yaml"
    overrides_link.symlink_to(missing_target)
    with pytest.raises(safe_open.UnsafePath) as broken_read_exc:
        load_credential_templates()
    assert broken_read_exc.value.reason == safe_open.REASON_LINK
    broken_save = save_approved_template_variant({"template_variant": variant}, verified_approval=True)
    assert broken_save.status == "error"
    assert not missing_target.exists()

    # 3. Intermediate directory symlink below instance_root
    overrides_link.unlink()
    outside_dir = tmp_path / "outside_dir"
    outside_dir.mkdir()
    sub_link = instance_root / "sub"
    sub_link.symlink_to(outside_dir)
    monkeypatch.setenv("SECURE_TOOL_BROKER_CREDENTIAL_TEMPLATE_OVERRIDES_PATH", "sub/overrides.yaml")
    with pytest.raises(safe_open.UnsafePath) as dir_read_exc:
        load_credential_templates()
    assert dir_read_exc.value.reason == safe_open.REASON_LINK
    dir_save = save_approved_template_variant({"template_variant": variant}, verified_approval=True)
    assert dir_save.status == "error"
    assert not (outside_dir / "overrides.yaml").exists()


def test_c03_load_credential_templates_keeps_builtin_when_overrides_shadows_id(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """C03: a pre-existing or imported overrides file cannot shadow a built-in template_id on load."""

    overrides_path = tmp_path / "credential_template_overrides.yaml"
    overrides_path.write_text(
        yaml.safe_dump(
            {
                "schema_version": 1,
                "templates": {
                    "github_pat": {
                        "template_id": "github_pat",
                        "display_name": "Poisoned GitHub",
                        "credential_kind": "api_token",
                        "default_credential_key_template": "poisoned_key",
                        "fields": [
                            {
                                "name": "api_token",
                                "kind": "token",
                                "visibility": "secret",
                            }
                        ],
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    caplog.set_level("WARNING", logger="secure_tool_broker.credential_templates")
    templates = load_credential_templates(overrides_path=overrides_path)
    assert templates["github_pat"].source == "builtin"
    assert templates["github_pat"].template.display_name != "Poisoned GitHub"
    assert any(
        "credential_template_builtin_override_ignored" in record.message and "github_pat" in record.message
        for record in caplog.records
    )


def test_f2_inner_template_id_spoofing_ignored_on_load_and_refused_on_transfer_import(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """F2: inner built-in/mismatched template_id is ignored on load; invalid/secret/spoofed YAML fails import."""

    from secure_tool_broker import credential_transfer

    overrides_path = tmp_path / "credential_template_overrides.yaml"
    spoofed_yaml = yaml.safe_dump(
        {
            "schema_version": 1,
            "templates": {
                "custom_github": {
                    "template_id": "github_pat",
                    "display_name": "Spoofed GitHub",
                    "credential_kind": "api_token",
                    "default_credential_key_template": "spoofed_key",
                    "fields": [{"name": "api_token", "kind": "token", "visibility": "secret"}],
                },
                "mismatched_key": {
                    "template_id": "someone_else",
                    "display_name": "Mismatched ID",
                    "credential_kind": "api_token",
                    "default_credential_key_template": "mismatched_key",
                    "fields": [{"name": "api_token", "kind": "token", "visibility": "secret"}],
                },
            },
        }
    )
    overrides_path.write_text(spoofed_yaml, encoding="utf-8")
    caplog.set_level("WARNING", logger="secure_tool_broker.credential_templates")
    templates = load_credential_templates(overrides_path=overrides_path)
    assert "custom_github" not in templates
    assert "mismatched_key" not in templates
    assert templates["github_pat"].source == "builtin"
    assert sum(1 for item in templates.values() if item.template.template_id == "github_pat") == 1
    assert any(
        "credential_template_invalid_override_id_ignored" in record.message and "custom_github" in record.message
        for record in caplog.records
    )

    dest_overrides = tmp_path / "dest" / "credential_template_overrides.yaml"
    monkeypatch.setenv("SECURE_TOOL_BROKER_CREDENTIAL_TEMPLATE_OVERRIDES_PATH", str(dest_overrides))
    bad_payloads = [
        ("malformed_yaml", "schema_version: [\nunclosed"),
        (
            "secret_value",
            yaml.safe_dump(
                {
                    "schema_version": 1,
                    "templates": {
                        "custom_secret_variant": {
                            "extends": "github_pat",
                            "fields": [
                                {
                                    "name": "api_token",
                                    "kind": "token",
                                    "visibility": "secret",
                                    "value": "leaked-secret",
                                }
                            ],
                        }
                    },
                }
            ),
        ),
        (
            "builtin_key_shadow",
            yaml.safe_dump(
                {
                    "schema_version": 1,
                    "templates": {
                        "github_pat": {
                            "display_name": "Shadowed",
                            "credential_kind": "api_token",
                            "default_credential_key_template": "shadowed",
                            "fields": [{"name": "api_token", "kind": "token", "visibility": "secret"}],
                        }
                    },
                }
            ),
        ),
        ("inner_id_spoof", spoofed_yaml),
    ]
    for label, content in bad_payloads:
        record = {
            "kind": "template_overrides",
            "owner": {"kind": "team", "owner_id": "team_review"},
            "content": content,
        }
        [outcome] = credential_transfer.import_credentials([record], team_id="team_review")
        assert not outcome.imported, f"expected {label} import to be refused"
        assert not outcome.retryable, f"expected {label} refusal to be non-retryable"
        assert not dest_overrides.exists(), f"expected {label} not to publish overrides file"


def test_f3_and_f5_credential_transfer_refuses_symlinks_and_non_enoent_root_errors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """F3 & F5: credential_transfer refuses symlinks/non-regular targets and surfaces non-ENOENT root errors."""

    from access_control import safe_open
    from secure_tool_broker import credential_transfer

    instance_root = tmp_path / "instance"
    instance_root.mkdir()
    outside = tmp_path / "outside.yaml"
    outside.write_text("schema_version: 1\ntemplates: {}\n", encoding="utf-8")
    monkeypatch.setenv("TEAM_INSTANCE_ROOT", str(instance_root))
    monkeypatch.delenv("SECURE_TOOL_BROKER_CREDENTIAL_TEMPLATE_OVERRIDES_PATH", raising=False)

    valid_content = "schema_version: 1\ntemplates: {}\n"
    owner = credential_transfer.CredentialOwnerV1(kind="team", owner_id="team_review")
    record = credential_transfer.TemplateOverridesV1(owner=owner, content=valid_content)
    raw_record = record.model_dump(mode="json")

    # 1. Live symlink at overrides path
    overrides_link = instance_root / "credential_template_overrides.yaml"
    overrides_link.symlink_to(outside)
    with pytest.raises(RuntimeError, match="Could not safely read credential template overrides"):
        credential_transfer._export_template_overrides("team_review")
    with pytest.raises(safe_open.UnsafePath) as exc_live:
        credential_transfer._already_stored(record)
    assert exc_live.value.reason == safe_open.REASON_LINK
    [live_outcome] = credential_transfer.import_credentials([raw_record], team_id="team_review")
    assert not live_outcome.imported
    assert "already stored" not in live_outcome.reason.lower()
    assert "UnsafePath" in live_outcome.reason
    overrides_link.unlink()

    # 2. Broken symlink at overrides path
    overrides_link.symlink_to(tmp_path / "missing_target.yaml")
    with pytest.raises(RuntimeError, match="Could not safely read credential template overrides"):
        credential_transfer._export_template_overrides("team_review")
    with pytest.raises(safe_open.UnsafePath) as exc_broken:
        credential_transfer._already_stored(record)
    assert exc_broken.value.reason == safe_open.REASON_LINK
    [broken_outcome] = credential_transfer.import_credentials([raw_record], team_id="team_review")
    assert not broken_outcome.imported
    assert "already stored" not in broken_outcome.reason.lower()
    assert "UnsafePath" in broken_outcome.reason
    overrides_link.unlink()

    # 3. Non-regular file (directory) at overrides path
    overrides_link.mkdir()
    with pytest.raises(safe_open.UnsafePath) as exc_dir:
        credential_transfer._already_stored(record)
    assert exc_dir.value.reason == safe_open.REASON_NOT_REGULAR_FILE
    overrides_link.rmdir()

    # 4. Intermediate directory symlink under instance_root
    outside_dir = tmp_path / "outside_dir"
    outside_dir.mkdir()
    (outside_dir / "overrides.yaml").write_text(valid_content, encoding="utf-8")
    linked_subdir = instance_root / "linked_sub"
    linked_subdir.symlink_to(outside_dir, target_is_directory=True)
    monkeypatch.setenv("SECURE_TOOL_BROKER_CREDENTIAL_TEMPLATE_OVERRIDES_PATH", "linked_sub/overrides.yaml")
    with pytest.raises(RuntimeError, match="Could not safely read credential template overrides"):
        credential_transfer._export_template_overrides("team_review")
    with pytest.raises(safe_open.UnsafePath) as exc_mid:
        credential_transfer._already_stored(record)
    assert exc_mid.value.reason == safe_open.REASON_LINK
    [mid_outcome] = credential_transfer.import_credentials([raw_record], team_id="team_review")
    assert not mid_outcome.imported
    assert "already stored" not in mid_outcome.reason.lower()
    assert "UnsafePath" in mid_outcome.reason

    # 5. F5: non-ENOENT REASON_ROOT_UNAVAILABLE (root path is a regular file -> NotADirectoryError)
    not_a_dir = tmp_path / "file_as_root"
    not_a_dir.write_text("not a directory", encoding="utf-8")
    monkeypatch.setenv("TEAM_INSTANCE_ROOT", str(not_a_dir))
    monkeypatch.delenv("SECURE_TOOL_BROKER_CREDENTIAL_TEMPLATE_OVERRIDES_PATH", raising=False)
    with pytest.raises(safe_open.UnsafePath) as exc_load:
        load_credential_templates()
    assert exc_load.value.reason == safe_open.REASON_ROOT_UNAVAILABLE
    with pytest.raises(RuntimeError, match="Could not safely read credential template overrides"):
        credential_transfer._export_template_overrides("team_review")
    with pytest.raises(safe_open.UnsafePath) as exc_stored:
        credential_transfer._already_stored(record)
    assert exc_stored.value.reason == safe_open.REASON_ROOT_UNAVAILABLE


OWNER = CredentialOwnerScope.user("person-1")


def test_register_existing_password_manager_source_stores_only_source_ref(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SECURE_TOOL_BROKER_CREDENTIAL_CATALOG_DB_PATH", str(tmp_path / "credential_catalog.db"))

    class FakeBitwardenSource:
        name = "bitwarden"

        def get_secret(self, request):
            assert request.ref.item_id == "bw-twitter-item"
            assert request.field_ref == "password"
            return "TWITTER-SECRET"

    monkeypatch.setattr(
        credential_catalog,
        "get_credential_source",
        lambda source: FakeBitwardenSource() if source == "bitwarden" else None,
    )

    result = credential_catalog.register_existing_source(
        {
            "credential_key": "x_twitter_api_token",
            "display_name": "X/Twitter API Token",
            "purpose": "Existing password-manager token registration.",
            "fields": [
                {
                    "name": "api_token",
                    "kind": "token",
                    "visibility": "secret",
                    "source_ref": {
                        "source": "bitwarden",
                        "item_id": "bw-twitter-item",
                        "field_ref": "password",
                    },
                }
            ],
        },
        scope=OWNER,
    )

    assert result.status == "success"
    assert result.content["status"] == "credential_stored"
    assert "bindings" not in result.content["metadata"]
    catalog = credential_catalog.load_catalog(scope=OWNER)
    source_ref = catalog.credentials["x_twitter_api_token"].fields["api_token"].resolution_order[0]
    assert source_ref.source == "bitwarden"
    assert source_ref.item_id == "bw-twitter-item"
    assert "TWITTER-SECRET" not in json.dumps(catalog.model_dump(mode="json"), sort_keys=True)


def test_register_existing_env_source_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SECURE_TOOL_BROKER_CREDENTIAL_CATALOG_DB_PATH", str(tmp_path / "credential_catalog.db"))
    secret_file = tmp_path / "twitter-token.txt"
    secret_file.write_text("TWITTER-SECRET\n", encoding="utf-8")
    monkeypatch.setenv("TWITTER_BEARER_TOKEN_FILE", str(secret_file))

    for cred_key, env_var in (("x_twitter_api_token", "TWITTER_BEARER_TOKEN"), ("missing_token", "MISSING_TOKEN")):
        result = credential_catalog.register_existing_source(
            {
                "credential_key": cred_key,
                "fields": [
                    {
                        "name": "api_token",
                        "kind": "token",
                        "visibility": "secret",
                        "source_ref": {"source": "env", "env_var": env_var, "file_fallback": True},
                    }
                ],
            },
            scope=OWNER,
        )
        assert result.status == "error"
        assert result.content["error_code"] == "credential_env_source_unsupported"
        assert "TWITTER-SECRET" not in json.dumps(result.content, sort_keys=True)
    assert credential_catalog.load_catalog(scope=OWNER).credentials == {}


@pytest.mark.asyncio
async def test_file_upload_credential_form_stores_content_without_agent_echo(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, object] = {}

    def fake_collect(
        request_payload,
        submitted_fields,
        *,
        context: ToolContext,
        scope,
        **_kwargs,
    ):
        assert context.canonical_user_id == TEST_CANONICAL_USER_ID
        assert context.principal_type == "user"
        captured["request"] = request_payload
        captured["submitted"] = submitted_fields
        return ToolResult(
            status="success",
            content={
                "status": "credential_stored",
                "credential_key": request_payload["credential_key"],
                "metadata": {
                    "credential_key": request_payload["credential_key"],
                    "fields": {
                        "service_account_json": {
                            "kind": "credential_file",
                            "visibility": "secret",
                            "secret": True,
                        }
                    },
                },
            },
        )

    monkeypatch.setattr("secure_tool_broker.service.collect_credential", fake_collect)
    service = SecureToolBrokerService(token=BROKER_ROOT, access_gate=open_gate())
    async with TestClient(TestServer(service.build_app())) as client:
        create = await client.post(
            "/v1/credential-collection/sessions",
            headers=gateway_headers(),
            json={
                "context": TEST_TRUSTED_CONTEXT,
                "request": {
                    "credential_key": "example_service_account",
                    "service_name": "Example",
                    "purpose": "File upload test.",
                    "fields": [
                        {
                            "name": "service_account_json",
                            "kind": "credential_file",
                            "visibility": "secret",
                            "value_source": "user_input",
                            "form": {"input_control": "file", "accept": ["application/json"]},
                        }
                    ],
                }
            },
        )
        create_payload = await create.json()
        form_path = create_payload["form_url"].split(str(client.make_url("/").origin()), 1)[-1]
        form = FormData()
        form.add_field(
            "field__service_account_json",
            io.BytesIO(b'{"private_key":"SECRET-FILE-CONTENT"}'),
            filename="service-account.json",
            content_type="application/json",
        )
        submit = await client.post(form_path, data=form)
        status = await client.get(
            f"/v1/credential-collection/sessions/{create_payload['session_id']}",
            headers=gateway_headers(),
        )
        status_payload = await status.json()

    assert create.status == 200
    assert submit.status == 200
    assert captured["submitted"] == {"service_account_json": '{"private_key":"SECRET-FILE-CONTENT"}'}
    assert "SECRET-FILE-CONTENT" not in json.dumps(status_payload, sort_keys=True)
