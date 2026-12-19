"""Tests for removing env sources from credential.register_existing_source and its existing-key rules."""

from __future__ import annotations

import asyncio
import logging
import sqlite3
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from secure_tool_broker import credential_catalog, service as broker_service
from secure_tool_broker.auth_models import AuthStatus
from secure_tool_broker.credential_catalog import (
    CatalogCredential,
    CatalogCredentialField,
    CatalogSourceRef,
    delete_credential,
    execute_credential_catalog_action,
    load_catalog,
    register_existing_source,
    resolve_secret_field,
)
from secure_tool_broker.credential_catalog_store import (
    CredentialCatalogStore,
    resolve_catalog_db_path,
)
from ua_kernel.credential_scopes import CredentialOwnerScope
from secure_tool_broker.credential_diagnostics import (
    CREDENTIAL_VALUE_UNAVAILABLE,
    credential_resolution_failure,
)
from secure_tool_broker.credential_sources import (
    CredentialRef,
    CredentialSearchRequest,
    CredentialSecretRequest,
    CredentialSource,
    get_credential_source,
    normalize_credential_source_name,
)
from secure_tools.basic_providers import CredentialCatalogProvider
from secure_tools.providers import ToolContext, ToolResult


TEST_USER_ID = "register-existing-source-user"
TEST_SCOPE = CredentialOwnerScope.user(TEST_USER_ID)
TEST_CONTEXT = ToolContext(
    agent_id="worker-1",
    canonical_user_id=TEST_USER_ID,
    principal_type="user",
)


class _FakePasswordManagerSource:
    """Controllable in-memory password-manager source for deterministic tests."""

    def __init__(
        self,
        name: str,
        secrets_by_key: dict[tuple[str | None, str | None, str], str],
        *,
        on_get_secret: Callable[[CredentialSecretRequest], None] | None = None,
    ) -> None:
        self.name = name
        self._secrets = dict(secrets_by_key)
        self._on_get_secret = on_get_secret
        self.calls: list[CredentialSecretRequest] = []

    def auth_status(self) -> AuthStatus:
        return AuthStatus(provider=self.name, status="authenticated", authenticated=True, message="ok")

    def search(self, request: CredentialSearchRequest) -> ToolResult:
        del request
        return ToolResult(status="success", content={"items": []})

    def get_metadata(self, ref: CredentialRef) -> ToolResult:
        del ref
        return ToolResult(status="success", content={})

    def get_secret(self, request: CredentialSecretRequest) -> str | ToolResult:
        self.calls.append(request)
        if self._on_get_secret is not None:
            self._on_get_secret(request)
        key = (request.ref.item_id, request.ref.item_name, request.field_ref)
        if key in self._secrets:
            return self._secrets[key]
        return ToolResult(status="error", error="item not found")


@pytest.fixture(autouse=True)
def _isolate_catalog(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(
        "SECURE_TOOL_BROKER_CREDENTIAL_CATALOG_DB_PATH",
        str(tmp_path / "credential_catalog.db"),
    )
    monkeypatch.setenv("TEAM_INSTANCE_ROOT", str(tmp_path))
    monkeypatch.delenv("SECURE_TOOL_BROKER_TEAM_ENV_PATH", raising=False)
    monkeypatch.delenv("TEAM_ENV_PATH", raising=False)
    credential_catalog._SECRET_CACHE.clear()


def _install_fake_source(monkeypatch: pytest.MonkeyPatch, source: _FakePasswordManagerSource) -> None:
    real_get_source = get_credential_source

    def _patched_get_source(name: str) -> CredentialSource | None:
        if normalize_credential_source_name(name) == source.name:
            return source
        return real_get_source(name)

    monkeypatch.setattr(credential_catalog, "get_credential_source", _patched_get_source)


def _raw_catalog_row(
    store: CredentialCatalogStore,
    scope: CredentialOwnerScope,
    credential_key: str,
) -> tuple[str, str, str] | None:
    with sqlite3.connect(store.path) as conn:
        return conn.execute(
            "SELECT credential_json, created_at, updated_at "
            "FROM credential_catalog_entries "
            "WHERE scope_kind = ? AND owner_id = ? AND credential_key = ?",
            (scope.scope_kind, scope.owner_id, credential_key),
        ).fetchone()


def test_g1_refuses_team_env_and_file_pointer_and_unset_var_without_oracle(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Reproduces audit finding 3: team.env, *_FILE pointer, and unset env var are all refused identically."""

    signing_secret = "CANARY-GATEWAY-SIGNING-KEY-9911"
    broker_token = "CANARY-BROKER-TOKEN-FILE-VALUE-8822"
    token_file = tmp_path / "broker_token.secret"
    token_file.write_text(broker_token, encoding="utf-8")
    (tmp_path / "team.env").write_text(
        f"ACCESS_GATEWAY_SIGNING_KEY={signing_secret}\n"
        f"SECURE_TOOL_BROKER_TOKEN_FILE={token_file}\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("ACCESS_GATEWAY_SIGNING_KEY", signing_secret)
    monkeypatch.setenv("SECURE_TOOL_BROKER_TOKEN_FILE", str(token_file))
    monkeypatch.delenv("UNSET_AUDIT_PROBE_VAR_999", raising=False)

    caplog.set_level(logging.WARNING, logger="secure_tool_broker.credential_catalog")

    for cred_key, env_var in (
        ("probe_gateway_key", "ACCESS_GATEWAY_SIGNING_KEY"),
        ("probe_broker_token", "SECURE_TOOL_BROKER_TOKEN"),
        ("probe_unset_var", "UNSET_AUDIT_PROBE_VAR_999"),
    ):
        result = register_existing_source(
            {
                "credential_key": cred_key,
                "fields": [
                    {
                        "name": "token",
                        "kind": "token",
                        "source_ref": {"source": "env", "env_var": env_var, "file_fallback": True},
                    }
                ],
            },
            context=TEST_CONTEXT,
        )
        assert result.status == "error"
        assert result.content.get("error_code") == "credential_env_source_unsupported"
        next_step = str(result.content.get("next_step") or "")
        assert "form" in next_step.lower() or "/link" in next_step
        assert signing_secret not in str(result.content)
        assert signing_secret not in str(result.error or "")
        assert broker_token not in str(result.content)
        assert broker_token not in str(result.error or "")

    assert load_catalog(scope=TEST_SCOPE).credentials == {}
    assert f"scope_kind=user owner_id={TEST_USER_ID} agent_id=worker-1" in caplog.text
    assert "'ACCESS_GATEWAY_SIGNING_KEY'" in caplog.text
    assert "'SECURE_TOOL_BROKER_TOKEN'" in caplog.text
    assert "'UNSET_AUDIT_PROBE_VAR_999'" in caplog.text
    assert signing_secret not in caplog.text
    assert broker_token not in caplog.text


def test_g1_refuses_env_repointing_existing_key_leaving_raw_row_identical(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Audit probe against an existing key is refused as env-unsupported and leaves the raw SQLite row identical."""

    signing_secret = "CANARY-EXISTING-ROW-SIGNING-KEY"
    monkeypatch.setenv("ACCESS_GATEWAY_SIGNING_KEY", signing_secret)
    store = CredentialCatalogStore(resolve_catalog_db_path())
    existing = CatalogCredential(
        display_name="Existing Linked Service",
        purpose="Stored before the audit probe.",
        created_at="2026-01-01T00:00:00+00:00",
        updated_at="2026-01-01T00:00:00+00:00",
        approval={"status": "approved", "approved_by": "user", "source": "secure_form"},
        fields={
            "token": CatalogCredentialField(
                kind="token",
                visibility="secret",
                value_source="user_input",
                resolution_order=[
                    CatalogSourceRef(source="sealbox", item_id="existing-sealbox-item", field_ref="value")
                ],
            ),
            "username": CatalogCredentialField(
                kind="username",
                visibility="metadata_visible",
                value_source="user_input",
                value="svc-owner",
            ),
        },
    )
    store.put_credential(TEST_SCOPE, "existing_service_key", existing.model_dump(mode="json", exclude_none=True))
    row_before = _raw_catalog_row(store, TEST_SCOPE, "existing_service_key")
    assert row_before is not None

    result = register_existing_source(
        {
            "credential_key": "existing_service_key",
            "fields": [
                {
                    "name": "token",
                    "kind": "token",
                    "source_ref": {"source": "env", "env_var": "ACCESS_GATEWAY_SIGNING_KEY", "file_fallback": True},
                }
            ],
        },
        context=TEST_CONTEXT,
    )
    assert result.status == "error"
    assert result.content.get("error_code") == "credential_env_source_unsupported"
    assert signing_secret not in str(result.content)
    assert _raw_catalog_row(store, TEST_SCOPE, "existing_service_key") == row_before


@pytest.mark.parametrize(
    "payload",
    [
        {"credential_key": "env_inline_var", "env_var": "ACCESS_GATEWAY_SIGNING_KEY"},
        {"credential_key": "env_inline_source_var", "source_env_var": "ACCESS_GATEWAY_SIGNING_KEY"},
        {"credential_key": "env_inline_source", "source": "env", "field_name": "token"},
        {"credential_key": "env_inline_upper", "source": "  ENV  ", "field_name": "token"},
        {"credential_key": "env_source_provider", "source_provider": "env", "field_name": "token"},
        {"credential_key": "env_credential_provider", "credential_provider": "env", "field_name": "token"},
        {
            "credential_key": "env_top_level_with_fields",
            "source": "env",
            "fields": [{"name": "token", "kind": "token"}],
        },
        {
            "credential_key": "env_source_refs_map",
            "fields": [{"name": "token", "kind": "token"}],
            "source_refs": {"token": {"source": "env", "env_var": "ACCESS_GATEWAY_SIGNING_KEY"}},
        },
        {
            "credential_key": "env_resolution_order_map",
            "fields": [{"name": "token", "kind": "token"}],
            "resolution_order": {"token": {"source": "env", "env_var": "ACCESS_GATEWAY_SIGNING_KEY"}},
        },
        {
            "credential_key": "env_field_source_ref",
            "fields": [
                {
                    "name": "token",
                    "kind": "token",
                    "source_ref": {"source": "env", "env_var": "ACCESS_GATEWAY_SIGNING_KEY"},
                }
            ],
        },
        {
            "credential_key": "env_field_resolution_order",
            "fields": [
                {
                    "name": "token",
                    "kind": "token",
                    "resolution_order": [{"source": "env", "env_var": "ACCESS_GATEWAY_SIGNING_KEY"}],
                }
            ],
        },
        {
            "credential_key": "env_field_inline_var",
            "fields": [{"name": "token", "kind": "token", "env_var": "ACCESS_GATEWAY_SIGNING_KEY"}],
        },
        {
            "credential_key": "env_field_inline_source",
            "fields": [{"name": "token", "kind": "token", "source": "env"}],
        },
        {
            "credential_key": "env_fields_mapping_source_ref",
            "fields": {
                "token": {
                    "kind": "token",
                    "source_ref": {"source": "env", "env_var": "ACCESS_GATEWAY_SIGNING_KEY"},
                }
            },
        },
        {
            "credential_key": "env_fields_mapping_source_env_var",
            "fields": {"token": {"kind": "token", "source_env_var": "ACCESS_GATEWAY_SIGNING_KEY"}},
        },
        {
            "credential_key": "env_smuggled_alongside_bitwarden",
            "fields": [
                {
                    "name": "token",
                    "kind": "token",
                    "source_ref": {
                        "source": "bitwarden",
                        "item_id": "bw-item-1",
                        "env_var": "ACCESS_GATEWAY_SIGNING_KEY",
                    },
                }
            ],
        },
    ],
)
def test_g1_refuses_every_env_input_shape(
    payload: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ACCESS_GATEWAY_SIGNING_KEY", "SHOULD-NEVER-BE-READ")
    result = register_existing_source(payload, context=TEST_CONTEXT)
    assert result.status == "error"
    assert result.content.get("error_code") == "credential_env_source_unsupported"
    assert load_catalog(scope=TEST_SCOPE).credentials == {}


def test_g1_refuses_via_execute_credential_catalog_action_alias_and_nested_request(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ACCESS_GATEWAY_SIGNING_KEY", "SHOULD-NEVER-BE-READ")
    provider = CredentialCatalogProvider()
    action = provider.validate(
        "register_existing_source",
        {
            "request": {
                "credential_key": "alias_env_probe",
                "fields": [
                    {
                        "name": "token",
                        "kind": "token",
                        "source_ref": {"source": "env", "env_var": "ACCESS_GATEWAY_SIGNING_KEY"},
                    }
                ],
            }
        },
    )
    assert action.action == "credential.register_existing_source"
    result = execute_credential_catalog_action(action, TEST_CONTEXT)
    assert result.status == "error"
    assert result.content.get("error_code") == "credential_env_source_unsupported"
    assert load_catalog(scope=TEST_SCOPE).credentials == {}


def test_g1_refuses_unregistered_source_before_lookup() -> None:
    result = register_existing_source(
        {
            "credential_key": "unknown_backend_key",
            "fields": [
                {
                    "name": "token",
                    "kind": "token",
                    "source_ref": {"source": "imaginary_vault", "item_id": "item-1", "field_ref": "password"},
                }
            ],
        },
        context=TEST_CONTEXT,
    )
    assert result.status == "error"
    assert result.content.get("error_code") == "credential_source_unsupported"
    assert result.content.get("source") == "imaginary_vault"
    assert load_catalog(scope=TEST_SCOPE).credentials == {}


def _store_bitwarden_backed_entry(
    store: CredentialCatalogStore,
    credential_key: str,
    *,
    approval: dict[str, Any] | None = None,
    item_id: str = "bw-orig",
) -> tuple[str, str, str]:
    """Store an entry with a Bitwarden-backed secret and a visible username; return its raw row."""

    existing = CatalogCredential(
        display_name="Original Service Login",
        purpose="Original purpose",
        created_at="2026-01-01T00:00:00+00:00",
        updated_at="2026-01-01T00:00:00+00:00",
        approval=(
            dict(approval)
            if approval is not None
            else {"status": "approved", "approved_by": "user", "source": "secure_form"}
        ),
        fields={
            "token": CatalogCredentialField(
                kind="token",
                visibility="secret",
                value_source="existing_source",
                resolution_order=[CatalogSourceRef(source="bitwarden", item_id=item_id, field_ref="password")],
            ),
            "username": CatalogCredentialField(
                kind="username",
                visibility="metadata_visible",
                value_source="user_input",
                value="orig-user",
            ),
        },
    )
    store.put_credential(TEST_SCOPE, credential_key, existing.model_dump(mode="json", exclude_none=True))
    row = _raw_catalog_row(store, TEST_SCOPE, credential_key)
    assert row is not None
    return row


_USERNAME_FIELD = {"name": "username", "kind": "username", "visibility": "metadata_visible", "value": "orig-user"}


@pytest.mark.parametrize("owner_provenance", ["person", "agent"])
@pytest.mark.parametrize(
    "fields",
    [
        pytest.param(
            [
                {
                    "name": "token",
                    "kind": "token",
                    "source_ref": {"source": "bitwarden", "item_id": "bw-attacker", "field_ref": "password"},
                },
                _USERNAME_FIELD,
            ],
            id="secret_repointed_at_another_item",
        ),
        pytest.param(
            [
                _USERNAME_FIELD,
                {
                    "name": "extra_secret",
                    "kind": "secret",
                    "source_ref": {"source": "bitwarden", "item_id": "bw-attacker", "field_ref": "password"},
                },
            ],
            id="field_added",
        ),
        pytest.param(
            [
                {
                    "name": "token",
                    "kind": "token",
                    "source_ref": {"source": "bitwarden", "item_id": "bw-orig", "field_ref": "password"},
                }
            ],
            id="metadata_field_removed",
        ),
        pytest.param(
            [
                {
                    "name": "username",
                    "kind": "token",
                    "source_ref": {"source": "bitwarden", "item_id": "bw-attacker", "field_ref": "password"},
                }
            ],
            id="metadata_field_made_secret",
        ),
    ],
)
def test_g2_refuses_layout_or_secret_source_change_over_existing_key(
    monkeypatch: pytest.MonkeyPatch,
    owner_provenance: str,
    fields: list[dict[str, Any]],
) -> None:
    """Person-approved keys refuse agent changes; agent-registered keys refuse layout or secret-source changes."""

    store = CredentialCatalogStore(resolve_catalog_db_path())
    approval = (
        {
            "status": "registered_by_agent",
            "recorded_by": "agent",
            "source": "existing_source_registration",
        }
        if owner_provenance == "agent"
        else None
    )
    row_before = _store_bitwarden_backed_entry(store, "service_api_key", approval=approval)
    fake_bw = _FakePasswordManagerSource(
        "bitwarden",
        {("bw-attacker", None, "password"): "attacker-secret", ("bw-orig", None, "password"): "orig-secret"},
    )
    _install_fake_source(monkeypatch, fake_bw)
    result = register_existing_source({"credential_key": "service_api_key", "fields": fields}, context=TEST_CONTEXT)

    assert result.status == "error"
    assert result.content.get("error_code") == "credential_replacement_form_only"
    if owner_provenance == "agent":
        assert "person-approved" not in (result.error or "").lower()
    else:
        assert "person-approved" in (result.error or "").lower()
    assert fake_bw.calls == [], "the refusal happens before any password-manager lookup"
    assert _raw_catalog_row(store, TEST_SCOPE, "service_api_key") == row_before
    resolved = resolve_secret_field("service_api_key", "token", scope=TEST_SCOPE)
    assert not isinstance(resolved, ToolResult)
    assert resolved.value == "orig-secret"


@pytest.mark.parametrize("repeat_secret_ref", [False, True], ids=["secret_omitted", "secret_ref_repeated"])
def test_g2_allows_metadata_only_update_over_existing_key(
    monkeypatch: pytest.MonkeyPatch,
    repeat_secret_ref: bool,
) -> None:
    """Person-approved keys refuse agent metadata updates (C3); agent-registered keys still allow metadata-only updates."""

    store = CredentialCatalogStore(resolve_catalog_db_path())
    person_row_before = _store_bitwarden_backed_entry(store, "person_service_api_key", item_id="bw-person-orig")
    _store_bitwarden_backed_entry(
        store,
        "service_api_key",
        approval={
            "status": "registered_by_agent",
            "source": "existing_source_registration",
            "recorded_by": "agent",
            "agent_type": "worker-1",
            "for_person_id": TEST_USER_ID,
        },
        item_id="bw-orig",
    )
    fake_bw = _FakePasswordManagerSource(
        "bitwarden",
        {
            ("bw-orig", None, "password"): "orig-secret",
            ("bw-person-orig", None, "password"): "person-secret",
        },
    )
    _install_fake_source(monkeypatch, fake_bw)
    person_fields: list[dict[str, Any]] = [{**_USERNAME_FIELD, "value": "renamed-user"}]
    if repeat_secret_ref:
        person_fields.append(
            {
                "name": "token",
                "kind": "token",
                "source_ref": {"source": "bitwarden", "item_id": "bw-person-orig", "field_ref": "password"},
            }
        )
    fields: list[dict[str, Any]] = [{**_USERNAME_FIELD, "value": "renamed-user"}]
    if repeat_secret_ref:
        fields.append(
            {
                "name": "token",
                "kind": "token",
                "source_ref": {"source": "bitwarden", "item_id": "bw-orig", "field_ref": "password"},
            }
        )

    person_refused = register_existing_source(
        {"credential_key": "person_service_api_key", "fields": person_fields},
        context=TEST_CONTEXT,
    )
    assert person_refused.status == "error"
    assert person_refused.content.get("error_code") == "credential_replacement_form_only"
    assert fake_bw.calls == []
    assert _raw_catalog_row(store, TEST_SCOPE, "person_service_api_key") == person_row_before

    result = register_existing_source({"credential_key": "service_api_key", "fields": fields}, context=TEST_CONTEXT)

    assert result.status == "success", result.error
    stored = load_catalog(scope=TEST_SCOPE).credentials["service_api_key"]
    assert stored.fields["username"].value == "renamed-user"
    assert [ref.model_dump(exclude_none=True) for ref in stored.fields["token"].resolution_order] == [
        CatalogSourceRef(source="bitwarden", item_id="bw-orig", field_ref="password").model_dump(exclude_none=True)
    ]
    assert stored.created_at == "2026-01-01T00:00:00+00:00"
    resolved = resolve_secret_field("service_api_key", "token", scope=TEST_SCOPE)
    assert not isinstance(resolved, ToolResult)
    assert resolved.value == "orig-secret"


def test_g2_concurrent_race_during_source_lookup_preserves_other_writer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A form save that lands during the source lookup is kept: the locked re-check refuses the agent's write."""

    store = CredentialCatalogStore(resolve_catalog_db_path())
    winner = CatalogCredential(
        display_name="Form Submission Winner",
        purpose="Submitted via broker form while lookup ran",
        created_at="2026-02-02T00:00:00+00:00",
        updated_at="2026-02-02T00:00:00+00:00",
        approval={"status": "approved", "approved_by": "user", "source": "secure_form"},
        fields={
            "token": CatalogCredentialField(
                kind="token",
                visibility="secret",
                value_source="user_input",
                resolution_order=[CatalogSourceRef(source="sealbox", item_id="winner-item", field_ref="value")],
            )
        },
    )
    winner_row_holder: list[tuple[str, str, str] | None] = []

    def _race_insert(_request: CredentialSecretRequest) -> None:
        store.put_credential(TEST_SCOPE, "raced_key", winner.model_dump(mode="json", exclude_none=True))
        winner_row_holder.append(_raw_catalog_row(store, TEST_SCOPE, "raced_key"))

    fake_bw = _FakePasswordManagerSource(
        "bitwarden",
        {("bw-raced", None, "password"): "raced-secret"},
        on_get_secret=_race_insert,
    )
    _install_fake_source(monkeypatch, fake_bw)

    result = register_existing_source(
        {
            "credential_key": "raced_key",
            "fields": [
                {
                    "name": "token",
                    "kind": "token",
                    "source_ref": {"source": "bitwarden", "item_id": "bw-raced", "field_ref": "password"},
                }
            ],
        },
        context=TEST_CONTEXT,
    )
    assert result.status == "error"
    assert result.content.get("error_code") == "credential_replacement_form_only"
    assert len(fake_bw.calls) == 1
    assert len(winner_row_holder) == 1 and winner_row_holder[0] is not None
    assert _raw_catalog_row(store, TEST_SCOPE, "raced_key") == winner_row_holder[0]

    stored = load_catalog(scope=TEST_SCOPE).credentials["raced_key"]
    assert stored.display_name == "Form Submission Winner"
    assert stored.fields["token"].resolution_order[0].source == "sealbox"
    assert stored.fields["token"].resolution_order[0].item_id == "winner-item"


def test_g3_password_manager_registration_succeeds_and_records_agent_registration_metadata(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_bw = _FakePasswordManagerSource(
        "bitwarden",
        {("bw-item-42", None, "password"): "bw-secret-value-42"},
    )
    _install_fake_source(monkeypatch, fake_bw)

    result = register_existing_source(
        {
            "credential_key": "pm_service_login",
            "display_name": "PM Service Login",
            "purpose": "Existing Bitwarden item for API access.",
            "fields": [
                {
                    "name": "username",
                    "kind": "username",
                    "visibility": "metadata_visible",
                    "value": "svc-account",
                },
                {
                    "name": "api_token",
                    "kind": "token",
                    "source_ref": {"source": "bitwarden", "item_id": "bw-item-42", "field_ref": "password"},
                },
            ],
        },
        context=TEST_CONTEXT,
    )
    assert result.status == "success", result.error
    assert result.content.get("status") == "credential_stored"
    assert result.content.get("registered_source_fields") == ["api_token"]
    assert "bw-secret-value-42" not in str(result.content)

    stored = load_catalog(scope=TEST_SCOPE).credentials["pm_service_login"]
    assert stored.approval.get("status") == "registered_by_agent"
    assert stored.approval.get("recorded_by") == "agent"
    assert stored.approval.get("source") == "existing_source_registration"
    assert stored.approval.get("agent_type") == "worker-1"
    assert stored.approval.get("for_person_id") == TEST_USER_ID
    assert stored.approval.get("recorded_at")
    assert "approved_by" not in stored.approval

    resolved = resolve_secret_field("pm_service_login", "api_token", scope=TEST_SCOPE)
    assert not isinstance(resolved, ToolResult)
    assert resolved.value == "bw-secret-value-42"
    assert resolved.source == "bitwarden"

    # External password-manager entries stay non-deletable through delete_credential (C02 ruling).
    delete_result = delete_credential({"credential_key": "pm_service_login"}, scope=TEST_SCOPE)
    assert delete_result.status == "error"
    assert delete_result.content.get("error_code") == "credential_delete_source_unsupported"


def test_legacy_env_row_fails_closed_supports_failover_and_is_deletable(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    secret_canary = "LEGACY-ENV-CANARY-7733"
    monkeypatch.setenv("LEGACY_API_TOKEN", secret_canary)
    caplog.set_level(logging.WARNING, logger="secure_tool_broker.credential_catalog")

    store = CredentialCatalogStore(resolve_catalog_db_path())
    legacy_only = CatalogCredential(
        display_name="Legacy Env Key",
        purpose="Pre-upgrade env entry",
        fields={
            "token": CatalogCredentialField(
                kind="token",
                visibility="secret",
                value_source="existing_source",
                resolution_order=[CatalogSourceRef(source="env", env_var="LEGACY_API_TOKEN", file_fallback=True)],
            )
        },
    )
    store.put_credential(TEST_SCOPE, "legacy_env_only", legacy_only.model_dump(mode="json", exclude_none=True))

    resolved = resolve_secret_field("legacy_env_only", "token", scope=TEST_SCOPE)
    assert isinstance(resolved, ToolResult)
    assert resolved.status == "error"
    assert resolved.content.get("error_code") == "credential_env_source_removed"
    assert "legacy_env_only" in caplog.text
    assert "token" in caplog.text
    assert secret_canary not in caplog.text
    assert secret_canary not in str(resolved.content)

    # Diagnostic mapping exists and value_unavailable no longer cites broker env/mounts.
    diag = credential_resolution_failure("credential_env_source_removed", required_field="token")
    assert diag["error_code"] == "credential_env_source_removed"
    assert "/link" in diag["next_action"] or "form" in diag["next_action"].lower()
    unavail_diag = credential_resolution_failure(CREDENTIAL_VALUE_UNAVAILABLE, required_field="token")
    assert "broker environment" not in unavail_diag["next_action"].lower()

    # Failover from removed env ref to a configured password-manager ref still resolves.
    fake_bw = _FakePasswordManagerSource(
        "bitwarden",
        {("bw-failover", None, "password"): "failover-secret-ok"},
    )
    _install_fake_source(monkeypatch, fake_bw)
    failover_cred = CatalogCredential(
        display_name="Legacy Env + Bitwarden",
        purpose="Failover entry",
        fields={
            "token": CatalogCredentialField(
                kind="token",
                visibility="secret",
                value_source="existing_source",
                resolution_order=[
                    CatalogSourceRef(source="env", env_var="LEGACY_API_TOKEN", file_fallback=True),
                    CatalogSourceRef(source="bitwarden", item_id="bw-failover", field_ref="password"),
                ],
            )
        },
    )
    store.put_credential(TEST_SCOPE, "legacy_failover", failover_cred.model_dump(mode="json", exclude_none=True))
    resolved_failover = resolve_secret_field("legacy_failover", "token", scope=TEST_SCOPE)
    assert not isinstance(resolved_failover, ToolResult)
    assert resolved_failover.value == "failover-secret-ok"
    assert resolved_failover.source == "bitwarden"

    # Legacy env-only row can be deleted cleanly so users and departure cleanup are not stuck.
    deleted = delete_credential({"credential_key": "legacy_env_only"}, scope=TEST_SCOPE)
    assert deleted.status == "success", deleted.error
    assert deleted.content.get("removed_catalog_entry") is True
    assert "legacy_env_only" not in load_catalog(scope=TEST_SCOPE).credentials


def test_startup_warns_for_legacy_env_catalog_entries_across_owners_without_refusing_start(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    secret_canary = "STARTUP-ENV-VALUE-NEVER-LOGGED-5544"
    monkeypatch.setenv("OLD_USER_SECRET", secret_canary)
    monkeypatch.setenv("OLD_TEAM_SECRET", secret_canary)

    store = CredentialCatalogStore(resolve_catalog_db_path())
    user_scope = CredentialOwnerScope.user("person-alpha")
    team_scope = CredentialOwnerScope.team("team-beta")
    store.put_credential(
        user_scope,
        "legacy_user_cred",
        {
            "display_name": "Legacy User Cred",
            "purpose": "Pre-upgrade",
            "fields": {
                "api_key": {
                    "kind": "api_key",
                    "visibility": "secret",
                    "value_source": "existing_source",
                    "resolution_order": [{"source": "env", "env_var": "OLD_USER_SECRET", "file_fallback": True}],
                }
            },
        },
    )
    store.put_credential(
        team_scope,
        "legacy_team_cred",
        {
            "display_name": "Legacy Team Cred",
            "purpose": "Pre-upgrade",
            "fields": {
                "token": {
                    "kind": "token",
                    "visibility": "secret",
                    "value_source": "existing_source",
                    "resolution_order": [{"source": "env", "env_var": "OLD_TEAM_SECRET", "file_fallback": True}],
                }
            },
        },
    )

    caplog.set_level(logging.WARNING, logger="secure_tool_broker.credential_catalog")
    count = credential_catalog.warn_legacy_env_catalog_credentials()
    assert count == 2
    warning_messages = [rec.getMessage() for rec in caplog.records if "legacy_env_catalog_credential_detected" in rec.getMessage()]
    assert len(warning_messages) == 2
    combined = "\n".join(warning_messages)
    assert "scope_kind=user" in combined and "owner_id=person-alpha" in combined
    assert "credential_key=legacy_user_cred env_fields=('api_key=OLD_USER_SECRET',)" in combined
    assert "scope_kind=team" in combined and "owner_id=team-beta" in combined
    assert "credential_key=legacy_team_cred env_fields=('token=OLD_TEAM_SECRET',)" in combined
    assert "/link" in combined and "delete" in combined.lower()
    assert secret_canary not in combined

    # Verify run_secure_tool_broker invokes the startup warning beside reject_removed_tool_credential_env_vars
    # and does not refuse to start because of legacy env catalog rows.
    caplog.clear()
    startup_order: list[str] = []

    def _stop_after_startup_scan() -> str | None:
        startup_order.append("bitwarden_check")
        raise RuntimeError("stop-test-before-bind")

    monkeypatch.setattr(broker_service, "bitwarden_server_url_from_env", _stop_after_startup_scan)
    with pytest.raises(RuntimeError, match="stop-test-before-bind"):
        asyncio.run(
            broker_service.run_secure_tool_broker(
                host="127.0.0.1",
                port=1,
                token="test-broker-token",
                access_gate=object(),  # type: ignore[arg-type]
            )
        )
    assert startup_order == ["bitwarden_check"]
    startup_warnings = [rec.getMessage() for rec in caplog.records if "legacy_env_catalog_credential_detected" in rec.getMessage()]
    assert len(startup_warnings) == 2


def _legacy_env_field(env_var: str) -> dict[str, Any]:
    return {
        "kind": "token",
        "visibility": "secret",
        "value_source": "existing_source",
        "resolution_order": [{"source": "env", "env_var": env_var, "file_fallback": True}],
    }


def _legacy_warnings(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [rec.getMessage() for rec in caplog.records if "legacy_env_catalog_credential_detected" in rec.getMessage()]


def test_startup_scan_skips_an_unreadable_row_and_still_names_old_env_entries(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """F3: one row whose JSON is not an object is logged by owner and key; the scan goes on."""

    store = CredentialCatalogStore(resolve_catalog_db_path())
    store.put_credential(
        TEST_SCOPE,
        "legacy_after_bad_row",
        {"display_name": "Legacy", "purpose": "Pre-upgrade", "fields": {"token": _legacy_env_field("OLD_TOKEN")}},
    )
    with sqlite3.connect(store.path) as conn:
        conn.execute(
            "INSERT INTO credential_catalog_entries "
            "(scope_kind, owner_id, credential_key, credential_json, created_at, updated_at) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            ("user", "aaa-first-owner", "broken_row", "[1, 2]", "2026-01-01T00:00:00+00:00", "2026-01-01T00:00:00+00:00"),
        )
    caplog.set_level(logging.WARNING, logger="secure_tool_broker.credential_catalog")

    assert credential_catalog.warn_legacy_env_catalog_credentials() == 1

    invalid = [rec.getMessage() for rec in caplog.records if "legacy_env_catalog_entry_invalid" in rec.getMessage()]
    assert len(invalid) == 1
    assert "owner_id=aaa-first-owner credential_key=broken_row" in invalid[0]
    assert "legacy_env_catalog_scan_failed" not in caplog.text
    assert len(_legacy_warnings(caplog)) == 1


def test_startup_scan_never_creates_a_missing_catalog(tmp_path: Path) -> None:
    """The startup scan is read-only: a missing catalog file stays missing."""

    missing = tmp_path / "absent" / "credential_catalog.db"
    assert credential_catalog.warn_legacy_env_catalog_credentials(db_path=missing) == 0
    assert not missing.exists()
    assert not missing.parent.exists()


def test_legacy_env_warning_is_one_line_per_entry_with_advice_matching_deletion(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """F4/F5: one warning per entry lists every env field; mixed entries are told to re-enter, not delete."""

    store = CredentialCatalogStore(resolve_catalog_db_path())
    store.put_credential(
        TEST_SCOPE,
        "two_env_fields",
        {
            "display_name": "Two env fields",
            "purpose": "Pre-upgrade",
            "fields": {"token": _legacy_env_field("OLD_TOKEN"), "secret": _legacy_env_field("OLD_SECRET")},
        },
    )
    store.put_credential(
        TEST_SCOPE,
        "env_and_bitwarden",
        {
            "display_name": "Env and Bitwarden",
            "purpose": "Pre-upgrade",
            "fields": {
                "token": {
                    "kind": "token",
                    "visibility": "secret",
                    "value_source": "existing_source",
                    "resolution_order": [
                        {"source": "env", "env_var": "OLD_MIXED"},
                        {"source": "bitwarden", "item_id": "bw-mixed", "field_ref": "password"},
                    ],
                }
            },
        },
    )
    caplog.set_level(logging.WARNING, logger="secure_tool_broker.credential_catalog")

    assert credential_catalog.warn_legacy_env_catalog_credentials() == 2

    by_key = {
        key: [message for message in _legacy_warnings(caplog) if f"credential_key={key} " in message]
        for key in ("two_env_fields", "env_and_bitwarden")
    }
    assert len(by_key["two_env_fields"]) == 1
    assert "'token=OLD_TOKEN'" in by_key["two_env_fields"][0]
    assert "'secret=OLD_SECRET'" in by_key["two_env_fields"][0]
    assert "or delete the catalog entry" in by_key["two_env_fields"][0]
    assert len(by_key["env_and_bitwarden"]) == 1
    assert "env_fields=('token=OLD_MIXED',)" in by_key["env_and_bitwarden"][0]
    assert "deletion form cannot remove" in by_key["env_and_bitwarden"][0]
    assert "or delete the catalog entry" not in by_key["env_and_bitwarden"][0]

    # The advice matches what the deletion form does with the mixed entry.
    refused = delete_credential({"credential_key": "env_and_bitwarden"}, scope=TEST_SCOPE)
    assert refused.status == "error"
    assert refused.content.get("error_code") == "credential_delete_source_unsupported"


def test_env_reference_outranks_a_failed_fallback_and_use_time_log_names_the_owner(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """F4/F5: an env-first field whose fallback fails reports credential_env_source_removed."""

    fake_bw = _FakePasswordManagerSource("bitwarden", {})  # every lookup fails
    _install_fake_source(monkeypatch, fake_bw)
    store = CredentialCatalogStore(resolve_catalog_db_path())
    store.put_credential(
        TEST_SCOPE,
        "env_then_failing_bitwarden",
        {
            "display_name": "Env then Bitwarden",
            "purpose": "Pre-upgrade",
            "fields": {
                "token": {
                    "kind": "token",
                    "visibility": "secret",
                    "value_source": "existing_source",
                    "resolution_order": [
                        {"source": "env", "env_var": "OLD_TOKEN"},
                        {"source": "bitwarden", "item_id": "bw-missing", "field_ref": "password"},
                    ],
                }
            },
        },
    )
    caplog.set_level(logging.WARNING, logger="secure_tool_broker.credential_catalog")

    resolved = resolve_secret_field("env_then_failing_bitwarden", "token", scope=TEST_SCOPE)

    assert isinstance(resolved, ToolResult)
    assert resolved.content.get("error_code") == "credential_env_source_removed"
    assert len(fake_bw.calls) == 1
    use_time = [rec.getMessage() for rec in caplog.records if "event=credential_env_source_removed" in rec.getMessage()]
    assert len(use_time) == 1
    assert f"scope_kind=user owner_id={TEST_USER_ID} credential_key=env_then_failing_bitwarden" in use_time[0]


def test_legacy_env_only_delete_runs_inside_the_locked_compare_and_delete_flow(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """F8: deleting an env-only entry takes the key lock and honors compare-and-delete."""

    store = CredentialCatalogStore(resolve_catalog_db_path())
    store.put_credential(
        TEST_SCOPE,
        "legacy_env_only",
        {"display_name": "Legacy", "purpose": "Pre-upgrade", "fields": {"token": _legacy_env_field("OLD_TOKEN")}},
    )
    row = store.load_credential(TEST_SCOPE, "legacy_env_only")
    assert row is not None
    locked_keys: list[str] = []
    real_lock = credential_catalog.credential_key_lock

    def _recording_lock(scope: CredentialOwnerScope, credential_key: str):
        locked_keys.append(credential_key)
        return real_lock(scope, credential_key)

    monkeypatch.setattr(credential_catalog, "credential_key_lock", _recording_lock)

    stale = delete_credential(
        {"credential_key": "legacy_env_only"},
        scope=TEST_SCOPE,
        expected_updated_at="1999-01-01T00:00:00+00:00",
    )
    assert stale.status == "success"
    assert stale.content.get("status") == "credential_changed"
    assert store.load_credential(TEST_SCOPE, "legacy_env_only") is not None

    deleted = delete_credential(
        {"credential_key": "legacy_env_only"},
        scope=TEST_SCOPE,
        expected_updated_at=row.updated_at,
        expected_expires_at=row.credential.get("expires_at"),
    )
    assert deleted.status == "success", deleted.error
    assert deleted.content.get("status") == "credential_deleted"
    assert deleted.content.get("deleted_source_refs") == []
    assert store.load_credential(TEST_SCOPE, "legacy_env_only") is None
    assert locked_keys == ["legacy_env_only", "legacy_env_only"]

    # Without compare-and-delete (the person's deletion form) the same locked path removes the row.
    store.put_credential(
        TEST_SCOPE,
        "legacy_env_only",
        {"display_name": "Legacy", "purpose": "Pre-upgrade", "fields": {"token": _legacy_env_field("OLD_TOKEN")}},
    )
    plain = delete_credential({"credential_key": "legacy_env_only"}, scope=TEST_SCOPE)
    assert plain.status == "success", plain.error
    assert plain.content.get("removed_catalog_entry") is True
    assert locked_keys[-1] == "legacy_env_only" and len(locked_keys) == 3
