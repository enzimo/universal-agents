import json
from pathlib import Path

import pytest
import yaml

from secure_tool_broker import credential_catalog
from secure_tool_broker.credential_catalog_store import CredentialOwnerScope
from secure_tool_broker.credential_templates import (
    load_credential_templates,
    render_credential_template_request,
    save_approved_template_variant,
)


TEST_CANONICAL_USER_ID = "credential-template-test-user"
TEST_TRUSTED_CONTEXT = {
    "agent_id": "agent-1",
    "canonical_user_id": TEST_CANONICAL_USER_ID,
    "principal_type": "user",
}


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


def test_approved_template_variant_saved_only_after_approval(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    overrides_path = tmp_path / "credential_template_overrides.yaml"
    monkeypatch.setenv("SECURE_TOOL_BROKER_CREDENTIAL_TEMPLATE_OVERRIDES_PATH", str(overrides_path))
    rendered = render_credential_template_request(
        {
            "template_id": "generic_api_token",
            "service_name": "Example API",
            "augmentations": {"purpose": "Example-specific approved token."},
            "save_template_variant_on_approval": True,
        }
    )
    variant = rendered.content["template_variant"]

    unapproved = save_approved_template_variant({"template_variant": variant, "user_approved": False})
    assert unapproved.status == "error"
    assert not overrides_path.exists()

    approved = save_approved_template_variant({"template_variant": variant, "user_approved": True})
    assert approved.status == "success"
    saved = yaml.safe_load(overrides_path.read_text(encoding="utf-8"))
    assert approved.content["template_id"] in saved["templates"]
    assert "SECRET" not in overrides_path.read_text(encoding="utf-8")


OWNER = CredentialOwnerScope.user("person-1")


def test_register_existing_env_source_stores_only_source_ref(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SECURE_TOOL_BROKER_CREDENTIAL_CATALOG_DB_PATH", str(tmp_path / "credential_catalog.db"))
    secret_file = tmp_path / "twitter-token.txt"
    secret_file.write_text("TWITTER-SECRET\n", encoding="utf-8")
    monkeypatch.setenv("TWITTER_BEARER_TOKEN_FILE", str(secret_file))

    result = credential_catalog.register_existing_source(
        {
            "credential_key": "x_twitter_api_token",
            "display_name": "X/Twitter API Token",
            "purpose": "Bootstrap env token registration.",
            "fields": [
                {
                    "name": "api_token",
                    "kind": "token",
                    "visibility": "secret",
                    "source_ref": {
                        "source": "env",
                        "env_var": "TWITTER_BEARER_TOKEN",
                        "file_fallback": True,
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
    assert source_ref.env_var == "TWITTER_BEARER_TOKEN"
    assert "TWITTER-SECRET" not in json.dumps(catalog.model_dump(mode="json"), sort_keys=True)
