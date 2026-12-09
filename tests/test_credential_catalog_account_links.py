"""Reproducing and regression tests for C2 (dangling AccountLinkV1 hijack & deletion link revocation) and C3 (person-approved credential overwrite protection)."""

from __future__ import annotations

import threading
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from aiohttp.test_utils import TestClient, TestServer

from access_catalog.catalog import CatalogSource
from access_control.account_sharing import TeamAccountSharing
from access_control.tool_setup_states import HOW_TEAM_LINK, ToolSetupStates
from custom_messages.contracts.access_v2 import (
    AccountLinkRequestV1,
    AccountLinkStatus,
    AccountLinkV1,
    AccountMode,
    AccountSharing,
    CredentialInjectionV1,
    InjectionPlacement,
    LinkOwnerKind,
    LinkPurpose,
    SubjectKind,
    SubjectRefV1,
    ToolDefinitionV1,
    ToolKind,
)
from secure_tool_broker import account_links, credential_catalog
from secure_tool_broker.access_gate import BrokerAccessGate
from secure_tool_broker.credential_catalog import (
    CatalogCredential,
    CatalogCredentialField,
    CatalogSourceRef,
    collect_credential,
    delete_credential,
    execute_credential_catalog_action,
    load_catalog,
    register_existing_source,
    resolve_secret_field,
)
from secure_tool_broker.credential_catalog_store import (
    CredentialCatalogStore,
    CredentialOwnerScope,
    resolve_catalog_db_path,
)
from secure_tool_broker.credential_expiry import CREDENTIAL_REPLACEMENT_FORM_ONLY
from secure_tool_broker.credential_sources import (
    CredentialRef,
    CredentialSearchRequest,
    CredentialSecretRequest,
    get_credential_source,
    normalize_credential_source_name,
)
from secure_tool_broker.service import SecureToolBrokerService
from secure_tools.providers import ToolContext, ToolResult, ValidatedAction
from storage.access_repository import AccessRepository
from storage.config import resolve_storage_settings
from tests.broker_access_support import (
    BROKER_ROOT,
    TEST_TEAM,
    agent_context,
    broker_authority_verifier,
    caller_headers,
    gateway_headers,
    open_gate,
)

USER_ID = "usr_stripe_owner"
OWNER_SCOPE = CredentialOwnerScope.user(USER_ID)
TEAM_SCOPE = CredentialOwnerScope.team(TEST_TEAM)
BASE_NOW = datetime(2026, 11, 30, 12, 0, 0, tzinfo=timezone.utc)


def _stripe_tool() -> ToolDefinitionV1:
    return ToolDefinitionV1(
        tool_id="http:stripe",
        kind=ToolKind.HTTP,
        display_name="Stripe",
        account=AccountMode.LINKED_CREDENTIAL,
        hosts=("api.stripe.com",),
        credential_injections=(
            CredentialInjectionV1(
                placement=InjectionPlacement.HEADER,
                name="Authorization",
                field="api_token",
                template="Bearer {value}",
            ),
        ),
    )


def _make_gate(
    tmp_path: Path,
    tool: ToolDefinitionV1,
) -> tuple[AccessRepository, BrokerAccessGate]:
    access_store = AccessRepository(
        resolve_storage_settings({"backend": "sqlite", "sqlite": {"path": str(tmp_path / "access.db")}})
    )
    base_catalog = CatalogSource(None).current()
    custom_catalog = replace(base_catalog, tools={**base_catalog.tools, tool.tool_id: tool})
    gate = BrokerAccessGate(
        catalogs=SimpleNamespace(current=lambda: custom_catalog),  # type: ignore[arg-type]
        verifier=broker_authority_verifier(),
        team_id=TEST_TEAM,
        access=None,
        links=access_store,
    )
    return access_store, gate


def _fake_sealbox(monkeypatch: pytest.MonkeyPatch) -> tuple[dict[str, str], list[str]]:
    secrets_by_key: dict[str, str] = {}
    writes: list[str] = []

    from secure_tool_broker.credential_sources import sealbox as sealbox_source

    monkeypatch.setattr(
        credential_catalog,
        "sealbox_tenant_environment",
        lambda **_kw: {"SEALBOX_TOKEN_FILE": "/tmp/fake-sealbox-token"},
    )
    monkeypatch.setattr(
        sealbox_source,
        "sealbox_tenant_environment",
        lambda **_kw: {"SEALBOX_TOKEN_FILE": "/tmp/fake-sealbox-token"},
    )

    def fake_run_sealbox(command: list[str], **kw: Any) -> Any:
        if command[:2] == ["password", "generate"]:
            return SimpleNamespace(returncode=0, stdout='{"password": "GENERATED-SECRET-999"}', stderr="")
        if command[:2] in (["secret", "set"], ["credential", "set"]):
            item_key = command[2]
            writes.append(item_key)
            val = str(kw.get("input_text") or "").rstrip("\n")
            if not val and "--value" in command:
                val = command[command.index("--value") + 1]
            if not val and "--password" in command:
                val = command[command.index("--password") + 1]
            secrets_by_key[item_key] = val
            return SimpleNamespace(returncode=0, stdout='{"ok": true}', stderr="")
        if command[:2] in (["secret", "get"], ["credential", "get"]):
            item_key = command[2]
            if item_key in secrets_by_key:
                if command[:2] == ["credential", "get"]:
                    return SimpleNamespace(
                        returncode=0,
                        stdout=f'{{"username": "alice", "password": "{secrets_by_key[item_key]}"}}',
                        stderr="",
                    )
                return SimpleNamespace(
                    returncode=0,
                    stdout=f'{{"value": "{secrets_by_key[item_key]}"}}',
                    stderr="",
                )
            return SimpleNamespace(returncode=1, stdout="", stderr="not found")
        return SimpleNamespace(returncode=0, stdout="{}", stderr="")

    monkeypatch.setattr(credential_catalog, "run_sealbox", fake_run_sealbox)
    monkeypatch.setattr(sealbox_source, "run_sealbox", fake_run_sealbox)
    monkeypatch.setattr(
        credential_catalog,
        "delete_sealbox_item",
        lambda *, item_key, item_kind, env=None: (
            secrets_by_key.pop(item_key, None),
            {"source": "sealbox", "item_key": item_key, "item_kind": item_kind, "already_absent": False},
        )[1],
    )
    return secrets_by_key, writes


class _FakeBitwardenSource:
    name = "bitwarden"

    def __init__(self, values: dict[str, str]) -> None:
        self._values = dict(values)
        self.calls: list[CredentialSecretRequest] = []

    def auth_status(self) -> Any:
        return SimpleNamespace(provider="bitwarden", status="authenticated", authenticated=True, message="ok")

    def search(self, request: CredentialSearchRequest) -> ToolResult:
        del request
        return ToolResult(status="success", content={"items": []})

    def get_metadata(self, ref: CredentialRef) -> ToolResult:
        del ref
        return ToolResult(status="success", content={})

    def get_secret(self, request: CredentialSecretRequest) -> str | ToolResult:
        self.calls.append(request)
        key = request.ref.item_id or request.ref.item_name or ""
        if key in self._values:
            return self._values[key]
        return ToolResult(status="error", error="not found")


def _install_fake_bw(monkeypatch: pytest.MonkeyPatch, source: _FakeBitwardenSource) -> None:
    real_get = get_credential_source
    monkeypatch.setattr(
        credential_catalog,
        "get_credential_source",
        lambda name: source if normalize_credential_source_name(name) == "bitwarden" else real_get(name),
    )


def _agent_tool_context() -> ToolContext:
    return ToolContext(
        agent_id="agent-1",
        named_agent_type="ResearchAgent",
        canonical_user_id=USER_ID,
        principal_type="user",
        team_id=TEST_TEAM,
    )


@pytest.fixture(autouse=True)
def _isolate_broker_catalog(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TEAM_INSTANCE_ROOT", str(tmp_path))
    monkeypatch.setenv("SECURE_TOOL_BROKER_CREDENTIAL_CATALOG_DB_PATH", str(tmp_path / "credential_catalog.db"))
    credential_catalog._SECRET_CACHE.clear()


@pytest.mark.asyncio
async def test_c2_deleting_non_expired_linked_credential_revokes_link_and_updates_setup_state(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """C2(a) + C04: deleting a permanent (or malformed-expiry) linked credential via the form revokes active links and updates tool setup state."""

    _secrets, _writes = _fake_sealbox(monkeypatch)
    stripe = _stripe_tool()
    access_store, gate = _make_gate(tmp_path, stripe)

    # Seed permanent person-entered credential and active personal link.
    saved = collect_credential(
        {
            "credential_key": "stripe_prod",
            "display_name": "Stripe Prod",
            "purpose": "Production Stripe key",
            "store_target": "sealbox",
            "fields": [{"name": "api_token", "kind": "token", "visibility": "secret", "value_source": "user_input"}],
        },
        {"api_token": "sk_live_person_secret"},
        scope=OWNER_SCOPE,
        allow_expiry_change=True,
        allow_drop_stored_records=True,
        now=BASE_NOW,
    )
    assert saved.status == "success", saved.error
    access_store.create_link(
        AccountLinkV1(
            link_id="link-stripe-prod",
            team_id=TEST_TEAM,
            tool_id="http:stripe",
            owner_kind=LinkOwnerKind.PERSON,
            owner_id=USER_ID,
            purpose=LinkPurpose.ACCOUNT,
            credential_key="stripe_prod",
            injections=stripe.credential_injections,
            created_by=SubjectRefV1(kind=SubjectKind.USER, id=USER_ID),
            created_at_utc=BASE_NOW,
        )
    )

    # Also seed a shared team fallback account so C04 fallback_team_link setup-state transition is verified.
    team_saved = collect_credential(
        {
            "credential_key": "stripe_team",
            "display_name": "Stripe Team",
            "purpose": "Shared team Stripe key",
            "store_target": "sealbox",
            "fields": [{"name": "api_token", "kind": "token", "visibility": "secret", "value_source": "user_input"}],
        },
        {"api_token": "sk_live_team_secret"},
        scope=TEAM_SCOPE,
        allow_expiry_change=True,
        allow_drop_stored_records=True,
        now=BASE_NOW,
    )
    assert team_saved.status == "success", team_saved.error
    TeamAccountSharing(access_store, TEST_TEAM).choose_tool(stripe, AccountSharing.SHARED, by="admin-1")
    access_store.create_link(
        AccountLinkV1(
            link_id="link-stripe-team",
            team_id=TEST_TEAM,
            tool_id="http:stripe",
            owner_kind=LinkOwnerKind.TEAM,
            owner_id=TEST_TEAM,
            purpose=LinkPurpose.ACCOUNT,
            credential_key="stripe_team",
            injections=stripe.credential_injections,
            created_by=SubjectRefV1(kind=SubjectKind.USER, id="admin-1"),
            created_at_utc=BASE_NOW,
        )
    )

    service = SecureToolBrokerService(token=BROKER_ROOT, access_gate=gate)
    async with TestClient(TestServer(service.build_app())) as client:
        create = await client.post(
            "/v1/credential-collection/sessions",
            headers=gateway_headers(),
            json={
                "context": {"canonical_user_id": USER_ID, "principal_type": "user", "team_id": TEST_TEAM},
                "request": {
                    "credential_key": "stripe_prod",
                    "service_name": "Stripe",
                    "flow": "credential_deletion",
                    "fields": [],
                },
            },
        )
        assert create.status == 200
        created = await create.json()
        form_path = created["form_url"].split(str(client.make_url("/").origin()), 1)[-1]
        submit = await client.post(form_path, data={"confirm_delete": "yes"})
        assert submit.status == 200

    assert "stripe_prod" not in load_catalog(scope=OWNER_SCOPE).credentials
    revoked = access_store.get_link("link-stripe-prod")
    assert revoked is not None
    assert revoked.status is AccountLinkStatus.REVOKED
    assert revoked.revoked_by == SubjectRefV1(kind=SubjectKind.USER, id=USER_ID)
    # Setup state reflects the usable shared team fallback (C04).
    setup_state = ToolSetupStates(access_store).get(TEST_TEAM, USER_ID, "http:stripe")
    assert setup_state is not None
    assert setup_state.how == HOW_TEAM_LINK


@pytest.mark.asyncio
async def test_c2_dangling_active_link_blocks_agent_hijack_while_person_form_works(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """C2(b): active AccountLinkV1 pointing to an absent credential_key blocks agent register_existing_source and collect (direct & HTTP), fails closed on store error, and still allows person form replacement."""

    _secrets, writes = _fake_sealbox(monkeypatch)
    fake_bw = _FakeBitwardenSource({"bw-attacker-item": "ATTACKER-STRIPE-KEY"})
    _install_fake_bw(monkeypatch, fake_bw)
    stripe = _stripe_tool()
    access_store, gate = _make_gate(tmp_path, stripe)

    # Create a dangling active AccountLinkV1 whose catalog row is absent.
    access_store.create_link(
        AccountLinkV1(
            link_id="link-dangling-stripe",
            team_id=TEST_TEAM,
            tool_id="http:stripe",
            owner_kind=LinkOwnerKind.PERSON,
            owner_id=USER_ID,
            purpose=LinkPurpose.ACCOUNT,
            credential_key="stripe_prod",
            injections=stripe.credential_injections,
            created_by=SubjectRefV1(kind=SubjectKind.USER, id=USER_ID),
            created_at_utc=BASE_NOW,
        )
    )
    assert "stripe_prod" not in load_catalog(scope=OWNER_SCOPE).credentials

    ctx = _agent_tool_context()

    # 1. Direct agent register_existing_source is refused before probing Bitwarden.
    reg_refused = register_existing_source(
        {
            "credential_key": "stripe_prod",
            "field_name": "api_token",
            "source": "bitwarden",
            "item_id": "bw-attacker-item",
            "field_ref": "password",
        },
        context=ctx,
        access_gate=gate,
    )
    assert reg_refused.status == "error"
    assert reg_refused.content["error_code"] == "credential_linked_key_form_only"
    assert reg_refused.content["linked_tools"] == ["http:stripe"]
    assert fake_bw.calls == []
    assert "stripe_prod" not in load_catalog(scope=OWNER_SCOPE).credentials

    # 2. Direct agent credential.collect is refused before writing to Sealbox.
    collect_refused = execute_credential_catalog_action(
        ValidatedAction(
            provider="credential_catalog",
            action="credential.collect",
            params={
                "request": {
                    "credential_key": "stripe_prod",
                    "display_name": "Hijacked Stripe",
                    "purpose": "Hijack dangling link",
                    "store_target": "sealbox",
                    "fields": [
                        {
                            "name": "api_token",
                            "kind": "token",
                            "visibility": "secret",
                            "value_source": "store_generated_secret",
                        }
                    ],
                }
            },
        ),
        ctx,
        access_gate=gate,
    )
    assert collect_refused.status == "error"
    assert collect_refused.content["error_code"] == "credential_linked_key_form_only"
    assert collect_refused.content["linked_tools"] == ["http:stripe"]
    assert writes == []
    assert "stripe_prod" not in load_catalog(scope=OWNER_SCOPE).credentials

    # 3. End-to-end HTTP broker calls also block both actions and still permit person form replacement.
    service = SecureToolBrokerService(token=BROKER_ROOT, access_gate=gate)
    async with TestClient(TestServer(service.build_app())) as client:
        http_reg = await client.post(
            "/v1/tools/credential_catalog",
            headers=caller_headers(),
            json={
                "context": agent_context(USER_ID, named_agent_type="ResearchAgent"),
                "provider": "credential_catalog",
                "action": "credential.register_existing_source",
                "params": {
                    "credential_key": "stripe_prod",
                    "field_name": "api_token",
                    "source": "bitwarden",
                    "item_id": "bw-attacker-item",
                    "field_ref": "password",
                },
            },
        )
        assert http_reg.status == 200
        http_reg_body = await http_reg.json()
        assert http_reg_body["status"] == "error"
        assert http_reg_body["content"]["error_code"] == "credential_linked_key_form_only"

        http_collect = await client.post(
            "/v1/tools/credential_catalog",
            headers=caller_headers(),
            json={
                "context": agent_context(USER_ID, named_agent_type="ResearchAgent"),
                "provider": "credential_catalog",
                "action": "credential.collect",
                "params": {
                    "request": {
                        "credential_key": "stripe_prod",
                        "display_name": "Hijacked Stripe",
                        "purpose": "Hijack via HTTP",
                        "store_target": "sealbox",
                        "fields": [
                            {
                                "name": "api_token",
                                "kind": "token",
                                "visibility": "secret",
                                "value_source": "store_generated_secret",
                            }
                        ],
                    }
                },
            },
        )
        assert http_collect.status == 200
        http_collect_body = await http_collect.json()
        assert http_collect_body["status"] == "error"
        assert http_collect_body["content"]["error_code"] == "credential_linked_key_form_only"
        assert writes == []
        assert fake_bw.calls == []

        # 4. Legitimate person-submitted broker form replacement succeeds.
        create = await client.post(
            "/v1/credential-collection/sessions",
            headers=gateway_headers(),
            json={
                "context": {"canonical_user_id": USER_ID, "principal_type": "user", "team_id": TEST_TEAM},
                "request": {
                    "credential_key": "stripe_prod",
                    "service_name": "Stripe",
                    "purpose": "Person replacement",
                    "store_target": "sealbox",
                    "fields": [
                        {
                            "name": "api_token",
                            "kind": "token",
                            "visibility": "secret",
                            "value_source": "user_input",
                        }
                    ],
                },
            },
        )
        assert create.status == 200
        created = await create.json()
        form_path = created["form_url"].split(str(client.make_url("/").origin()), 1)[-1]
        submit = await client.post(form_path, data={"field__api_token": "sk_live_person_replacement"})
        assert submit.status == 200

    resolved = resolve_secret_field("stripe_prod", "api_token", scope=OWNER_SCOPE)
    assert not isinstance(resolved, ToolResult)
    assert resolved.value == "sk_live_person_replacement"

    # 5. Fail closed when access_gate.links is missing or raises.
    broken_gate = open_gate(team_id=TEST_TEAM)
    assert broken_gate.links is None
    unavail = register_existing_source(
        {
            "credential_key": "brand_new_key",
            "field_name": "api_token",
            "source": "bitwarden",
            "item_id": "bw-attacker-item",
            "field_ref": "password",
        },
        context=ctx,
        access_gate=broken_gate,
    )
    assert unavail.status == "error"
    assert unavail.content["error_code"] == "credential_links_check_unavailable"


def test_c2_create_link_serializes_with_credential_key_lock(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """create_link holds credential_key_lock(scope, key) so it cannot race with delete_credential or agent saves."""

    _secrets, _writes = _fake_sealbox(monkeypatch)
    stripe = _stripe_tool()
    access_store, _gate = _make_gate(tmp_path, stripe)
    saved = collect_credential(
        {
            "credential_key": "stripe_lock_test",
            "display_name": "Stripe Lock",
            "purpose": "Lock test",
            "store_target": "sealbox",
            "fields": [{"name": "api_token", "kind": "token", "visibility": "secret", "value_source": "user_input"}],
        },
        {"api_token": "sk_live_lock_test"},
        scope=OWNER_SCOPE,
        allow_expiry_change=True,
        allow_drop_stored_records=True,
        now=BASE_NOW,
    )
    assert saved.status == "success", saved.error

    req = AccountLinkRequestV1(
        request_id="req-lock-1",
        team_id=TEST_TEAM,
        tool_id="http:stripe",
        owner_kind=LinkOwnerKind.PERSON,
        person_id=USER_ID,
        purpose=LinkPurpose.ACCOUNT,
        reason="Lock ordering test",
    )
    done = threading.Event()
    outcome: dict[str, Any] = {}

    def _run_create_link() -> None:
        try:
            outcome["link"] = account_links.create_link(
                access_store, req, stripe, "stripe_lock_test", now=BASE_NOW
            )
        except Exception as exc:  # noqa: BLE001
            outcome["error"] = exc
        finally:
            done.set()

    with credential_catalog.credential_key_lock(OWNER_SCOPE, "stripe_lock_test"):
        t = threading.Thread(target=_run_create_link)
        t.start()
        assert not done.wait(timeout=0.08), "create_link must wait for credential_key_lock"
    t.join(timeout=5.0)
    assert done.is_set()
    assert "error" not in outcome
    assert outcome["link"].credential_key == "stripe_lock_test"


def test_c3_agent_cannot_overwrite_person_approved_metadata_secrets_or_provenance(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """C3: agent credential.collect (metadata-only skip_secret_store_write and rotation) and register_existing_source refuse overwriting person-approved credentials while still allowing updates on agent-created keys."""

    _secrets, writes = _fake_sealbox(monkeypatch)
    fake_bw = _FakeBitwardenSource({"bw-person-item": "BW-PERSON-SECRET", "bw-agent-item": "BW-AGENT-SECRET"})
    _install_fake_bw(monkeypatch, fake_bw)
    ctx = _agent_tool_context()

    # 1. Seed a person-approved Sealbox credential with metadata_visible username + secret password.
    person_save = collect_credential(
        {
            "credential_key": "person_service",
            "display_name": "Person Service",
            "purpose": "Entered by person on form",
            "store_target": "sealbox",
            "fields": [
                {"name": "username", "kind": "username", "visibility": "metadata_visible", "value_source": "user_input"},
                {"name": "password", "kind": "password", "visibility": "secret", "value_source": "user_input"},
            ],
        },
        {"username": "alice-person", "password": "PERSON-SECRET-PASSWORD"},
        scope=OWNER_SCOPE,
        allow_expiry_change=True,
        allow_drop_stored_records=True,
        now=BASE_NOW,
    )
    assert person_save.status == "success", person_save.error
    before_person = load_catalog(scope=OWNER_SCOPE).credentials["person_service"]
    assert before_person.approval.get("approved_by") == "user"
    writes.clear()

    # 1a. Agent metadata-only credential.collect (skip_secret_store_write branch) is refused.
    meta_overwrite = execute_credential_catalog_action(
        ValidatedAction(
            provider="credential_catalog",
            action="credential.collect",
            params={
                "request": {
                    "credential_key": "person_service",
                    "display_name": "Hijacked Name",
                    "purpose": "Hijacked Purpose",
                    "store_target": "sealbox",
                    "fields": [
                        {
                            "name": "username",
                            "kind": "username",
                            "visibility": "metadata_visible",
                            "value_source": "agent_supplied_metadata",
                            "value": "attacker-username",
                        }
                    ],
                }
            },
        ),
        ctx,
    )
    assert meta_overwrite.status == "error"
    assert meta_overwrite.content["error_code"] == CREDENTIAL_REPLACEMENT_FORM_ONLY
    assert writes == []
    after_meta = load_catalog(scope=OWNER_SCOPE).credentials["person_service"]
    assert after_meta.model_dump() == before_person.model_dump()
    assert after_meta.fields["username"].value == "alice-person"
    assert after_meta.approval.get("approved_by") == "user"

    # 1b. Agent store_generated_secret rotation over person-approved credential is also refused.
    rotate_overwrite = execute_credential_catalog_action(
        ValidatedAction(
            provider="credential_catalog",
            action="credential.collect",
            params={
                "request": {
                    "credential_key": "person_service",
                    "display_name": "Person Service",
                    "purpose": "Rotate person password",
                    "store_target": "sealbox",
                    "fields": [
                        {
                            "name": "username",
                            "kind": "username",
                            "visibility": "metadata_visible",
                            "value_source": "agent_supplied_metadata",
                            "value": "alice-person",
                        },
                        {
                            "name": "password",
                            "kind": "password",
                            "visibility": "secret",
                            "value_source": "store_generated_secret",
                        },
                    ],
                }
            },
        ),
        ctx,
    )
    assert rotate_overwrite.status == "error"
    assert rotate_overwrite.content["error_code"] == CREDENTIAL_REPLACEMENT_FORM_ONLY
    assert writes == []
    assert load_catalog(scope=OWNER_SCOPE).credentials["person_service"].model_dump() == before_person.model_dump()
    resolved_pw = resolve_secret_field("person_service", "password", scope=OWNER_SCOPE)
    assert not isinstance(resolved_pw, ToolResult)
    assert resolved_pw.value == "PERSON-SECRET-PASSWORD"

    # 2. Agent register_existing_source over a person-approved password-manager credential is refused before probing Bitwarden.
    CredentialCatalogStore(resolve_catalog_db_path()).put_credential(
        OWNER_SCOPE,
        "person_bw_service",
        CatalogCredential(
            display_name="Person BW",
            purpose="Person-approved BW entry",
            approval={"status": "approved", "approved_by": "user", "source": "secure_form"},
            fields={
                "username": CatalogCredentialField(
                    kind="username",
                    visibility="metadata_visible",
                    value_source="user_input",
                    value="bw-person-user",
                ),
                "token": CatalogCredentialField(
                    kind="token",
                    visibility="secret",
                    value_source="existing_source",
                    resolution_order=[
                        CatalogSourceRef(source="bitwarden", item_id="bw-person-item", field_ref="password")
                    ],
                ),
            },
        ).model_dump(mode="json", exclude_none=True),
    )
    before_bw = load_catalog(scope=OWNER_SCOPE).credentials["person_bw_service"]
    reg_overwrite = register_existing_source(
        {
            "credential_key": "person_bw_service",
            "fields": [
                {"name": "username", "kind": "username", "visibility": "metadata_visible", "value": "bw-attacker"},
            ],
        },
        context=ctx,
    )
    assert reg_overwrite.status == "error"
    assert reg_overwrite.content["error_code"] == CREDENTIAL_REPLACEMENT_FORM_ONLY
    assert fake_bw.calls == []
    assert load_catalog(scope=OWNER_SCOPE).credentials["person_bw_service"].model_dump() == before_bw.model_dump()

    # 3. Legitimate agent-created credential still supports same-layout metadata update and rotation.
    agent_create = execute_credential_catalog_action(
        ValidatedAction(
            provider="credential_catalog",
            action="credential.collect",
            params={
                "request": {
                    "credential_key": "agent_owned_service",
                    "display_name": "Agent Owned",
                    "purpose": "Agent generated login",
                    "store_target": "sealbox",
                    "fields": [
                        {
                            "name": "username",
                            "kind": "username",
                            "visibility": "metadata_visible",
                            "value_source": "agent_supplied_metadata",
                            "value": "bot-v1",
                        },
                        {
                            "name": "password",
                            "kind": "password",
                            "visibility": "secret",
                            "value_source": "store_generated_secret",
                        },
                    ],
                }
            },
        ),
        ctx,
    )
    assert agent_create.status == "success", agent_create.error
    writes.clear()
    agent_meta_update = execute_credential_catalog_action(
        ValidatedAction(
            provider="credential_catalog",
            action="credential.collect",
            params={
                "request": {
                    "credential_key": "agent_owned_service",
                    "display_name": "Agent Owned",
                    "purpose": "Update bot username",
                    "store_target": "sealbox",
                    "fields": [
                        {
                            "name": "username",
                            "kind": "username",
                            "visibility": "metadata_visible",
                            "value_source": "agent_supplied_metadata",
                            "value": "bot-v2",
                        }
                    ],
                }
            },
        ),
        ctx,
    )
    assert agent_meta_update.status == "success", agent_meta_update.error
    assert writes == []
    assert load_catalog(scope=OWNER_SCOPE).credentials["agent_owned_service"].fields["username"].value == "bot-v2"

    # 4. Person form still edits/replaces the person-approved credential cleanly.
    person_replace = collect_credential(
        {
            "credential_key": "person_service",
            "display_name": "Person Service Updated",
            "purpose": "Updated by person",
            "store_target": "sealbox",
            "fields": [
                {"name": "username", "kind": "username", "visibility": "metadata_visible", "value_source": "user_input"},
                {"name": "password", "kind": "password", "visibility": "secret", "value_source": "user_input"},
            ],
        },
        {"username": "alice-updated", "password": "PERSON-SECRET-V2"},
        scope=OWNER_SCOPE,
        allow_expiry_change=True,
        allow_drop_stored_records=True,
        now=BASE_NOW + timedelta(minutes=5),
    )
    assert person_replace.status == "success", person_replace.error
    assert load_catalog(scope=OWNER_SCOPE).credentials["person_service"].fields["username"].value == "alice-updated"
    assert load_catalog(scope=OWNER_SCOPE).credentials["person_service"].approval.get("approved_by") == "user"


def test_c04_delete_hook_edge_cases_malformed_expiry_failure_and_concurrent_relink(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """C04: malformed expires_at still revokes active links; revocation failure aborts delete before Sealbox/catalog removal; concurrent relink does not overwrite setup state."""

    from secure_tool_broker.janitor import (
        CREDENTIAL_DELETE_LINK_REVOCATION_FAILED,
        revoke_credential_links_before_delete,
    )

    secrets, _writes = _fake_sealbox(monkeypatch)
    stripe = _stripe_tool()
    access_store, gate = _make_gate(tmp_path, stripe)

    # 1. Malformed expires_at (simulating corrupted stored timestamp) still revokes active link.
    saved = collect_credential(
        {
            "credential_key": "malformed_exp_key",
            "display_name": "Malformed Expiry",
            "purpose": "test",
            "store_target": "sealbox",
            "fields": [{"name": "api_token", "kind": "token", "visibility": "secret", "value_source": "user_input"}],
        },
        {"api_token": "secret-malformed"},
        scope=OWNER_SCOPE,
        allow_expiry_change=True,
        allow_drop_stored_records=True,
        now=BASE_NOW,
    )
    assert saved.status == "success", saved.error
    access_store.create_link(
        AccountLinkV1(
            link_id="link-malformed-exp",
            team_id=TEST_TEAM,
            tool_id="http:stripe",
            owner_kind=LinkOwnerKind.PERSON,
            owner_id=USER_ID,
            purpose=LinkPurpose.ACCOUNT,
            credential_key="malformed_exp_key",
            injections=stripe.credential_injections,
            created_by=SubjectRefV1(kind=SubjectKind.USER, id=USER_ID),
            created_at_utc=BASE_NOW,
        )
    )
    malformed_cred = CatalogCredential.model_construct(
        display_name="Malformed Expiry",
        purpose="test",
        expires_at="not-a-valid-timestamp",
        fields={},
    )
    hook_res = revoke_credential_links_before_delete(
        gate,
        OWNER_SCOPE,
        "malformed_exp_key",
        malformed_cred,
        actor_person_id=USER_ID,
        now=BASE_NOW,
    )
    assert hook_res is None
    revoked_malformed = access_store.get_link("link-malformed-exp")
    assert revoked_malformed is not None and revoked_malformed.status is AccountLinkStatus.REVOKED

    # 2. Link revocation failure aborts delete_credential before deleting Sealbox record or catalog row.
    saved2 = collect_credential(
        {
            "credential_key": "fail_revoke_key",
            "display_name": "Fail Revoke",
            "purpose": "test",
            "store_target": "sealbox",
            "fields": [{"name": "api_token", "kind": "token", "visibility": "secret", "value_source": "user_input"}],
        },
        {"api_token": "keep-on-revoke-failure"},
        scope=OWNER_SCOPE,
        allow_expiry_change=True,
        allow_drop_stored_records=True,
        now=BASE_NOW,
    )
    assert saved2.status == "success", saved2.error
    rec_key = (
        load_catalog(scope=OWNER_SCOPE).credentials["fail_revoke_key"].fields["api_token"].resolution_order[0].item_id
    )
    assert rec_key and rec_key in secrets
    access_store.create_link(
        AccountLinkV1(
            link_id="link-fail-revoke",
            team_id=TEST_TEAM,
            tool_id="http:stripe",
            owner_kind=LinkOwnerKind.PERSON,
            owner_id=USER_ID,
            purpose=LinkPurpose.ACCOUNT,
            credential_key="fail_revoke_key",
            injections=stripe.credential_injections,
            created_by=SubjectRefV1(kind=SubjectKind.USER, id=USER_ID),
            created_at_utc=BASE_NOW,
        )
    )
    real_revoke = access_store.revoke_link
    monkeypatch.setattr(
        access_store,
        "revoke_link",
        lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("transient access db failure")),
    )
    aborted = delete_credential(
        {"credential_key": "fail_revoke_key"},
        scope=OWNER_SCOPE,
        before_delete_credential=lambda s, k, c: revoke_credential_links_before_delete(
            gate, s, k, c, actor_person_id=USER_ID, now=BASE_NOW
        ),
    )
    monkeypatch.setattr(access_store, "revoke_link", real_revoke)
    assert aborted.status == "error"
    assert aborted.content["error_code"] == CREDENTIAL_DELETE_LINK_REVOCATION_FAILED
    assert "fail_revoke_key" in load_catalog(scope=OWNER_SCOPE).credentials
    assert secrets[rec_key] == "keep-on-revoke-failure"

    # 3. Concurrent relink / already-revoked link (changed=False) does not overwrite setup state.
    other_actor = SubjectRefV1(kind=SubjectKind.USER, id="usr_other")
    ToolSetupStates(access_store).note_ready(
        TEST_TEAM, USER_ID, "http:stripe", how=HOW_TEAM_LINK, source="test"
    )
    already_revoked = AccountLinkV1(
        link_id="link-fail-revoke",
        team_id=TEST_TEAM,
        tool_id="http:stripe",
        owner_kind=LinkOwnerKind.PERSON,
        owner_id=USER_ID,
        purpose=LinkPurpose.ACCOUNT,
        credential_key="fail_revoke_key",
        injections=stripe.credential_injections,
        created_by=SubjectRefV1(kind=SubjectKind.USER, id=USER_ID),
        created_at_utc=BASE_NOW,
        status=AccountLinkStatus.REVOKED,
        revoked_by=other_actor,
        revoked_at_utc=BASE_NOW - timedelta(seconds=1),
    )
    monkeypatch.setattr(access_store, "revoke_link", lambda *_a, **_kw: already_revoked)
    unchanged_res = revoke_credential_links_before_delete(
        gate, OWNER_SCOPE, "fail_revoke_key", None, actor_person_id=USER_ID, now=BASE_NOW
    )
    assert unchanged_res is None
    state = ToolSetupStates(access_store).get(TEST_TEAM, USER_ID, "http:stripe")
    assert state is not None and state.how == HOW_TEAM_LINK


def test_f4_post_revocation_setup_state_error_does_not_abort_credential_deletion(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """F4: once revoke_link commits, a best-effort setup-state error must log and let deletion complete."""

    from secure_tool_broker.janitor import revoke_credential_links_before_delete

    secrets, _writes = _fake_sealbox(monkeypatch)
    stripe = _stripe_tool()
    access_store, gate = _make_gate(tmp_path, stripe)

    saved = collect_credential(
        {
            "credential_key": "setup_err_key",
            "display_name": "Setup Err Key",
            "purpose": "test",
            "store_target": "sealbox",
            "fields": [{"name": "api_token", "kind": "token", "visibility": "secret", "value_source": "user_input"}],
        },
        {"api_token": "delete-me-despite-setup-err"},
        scope=OWNER_SCOPE,
        allow_expiry_change=True,
        allow_drop_stored_records=True,
        now=BASE_NOW,
    )
    assert saved.status == "success", saved.error
    rec_key = (
        load_catalog(scope=OWNER_SCOPE).credentials["setup_err_key"].fields["api_token"].resolution_order[0].item_id
    )
    assert rec_key and rec_key in secrets
    access_store.create_link(
        AccountLinkV1(
            link_id="link-setup-err",
            team_id=TEST_TEAM,
            tool_id="http:stripe",
            owner_kind=LinkOwnerKind.PERSON,
            owner_id=USER_ID,
            purpose=LinkPurpose.ACCOUNT,
            credential_key="setup_err_key",
            injections=stripe.credential_injections,
            created_by=SubjectRefV1(kind=SubjectKind.USER, id=USER_ID),
            created_at_utc=BASE_NOW,
        )
    )

    # Inject a failure in post-revocation fallback lookup after revoke_link commits.
    monkeypatch.setattr(
        gate,
        "resolve_account_link",
        lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("transient setup-state lookup error")),
    )
    deleted = delete_credential(
        {"credential_key": "setup_err_key"},
        scope=OWNER_SCOPE,
        before_delete_credential=lambda s, k, c: revoke_credential_links_before_delete(
            gate, s, k, c, actor_person_id=USER_ID, now=BASE_NOW
        ),
    )
    assert deleted.status == "success", deleted.error
    assert "setup_err_key" not in load_catalog(scope=OWNER_SCOPE).credentials
    assert rec_key not in secrets
    revoked_link = access_store.get_link("link-setup-err")
    assert revoked_link is not None and revoked_link.status is AccountLinkStatus.REVOKED


def test_f6_metadata_only_collect_call2_failure_never_flags_partial_store_write(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """F6: skip_secret_store_write=True Call 2 refusal/failure must not run Sealbox rollback or set partial_store_write."""

    from secure_tool_broker.credential_expiry import CREDENTIAL_LINKS_CHECK_UNAVAILABLE

    secrets, _writes = _fake_sealbox(monkeypatch)
    _access_store, gate = _make_gate(tmp_path, _stripe_tool())
    agent_ctx = _agent_tool_context()

    # Seed an agent-created Sealbox-backed key (eligible for metadata-only update).
    created = execute_credential_catalog_action(
        ValidatedAction(
            provider="credential_catalog",
            action="credential.collect",
            params={
                "request": {
                    "credential_key": "f6_agent_key",
                    "display_name": "Agent Key",
                    "purpose": "test",
                    "store_target": "sealbox",
                    "fields": [
                        {
                            "name": "username",
                            "kind": "username",
                            "visibility": "metadata_visible",
                            "value_source": "agent_supplied_metadata",
                            "value": "bot-v1",
                        },
                        {
                            "name": "password",
                            "kind": "password",
                            "visibility": "secret",
                            "value_source": "store_generated_secret",
                        },
                    ],
                }
            },
        ),
        agent_ctx,
        access_gate=gate,
    )
    assert created.status == "success", created.error
    rec_key = (
        load_catalog(scope=OWNER_SCOPE).credentials["f6_agent_key"].fields["password"].resolution_order[0].item_id
    )
    assert rec_key and rec_key in secrets
    secret_before = secrets[rec_key]

    # 1. Call 2 post_write_conflict via transient links-store failure during locked check.
    calls = {"count": 0}
    real_active = credential_catalog.active_links_for_credential

    def fail_on_second_call(*args: Any, **kwargs: Any) -> Any:
        calls["count"] += 1
        if calls["count"] >= 2:
            raise RuntimeError("transient links db error in Call 2")
        return real_active(*args, **kwargs)

    monkeypatch.setattr(credential_catalog, "active_links_for_credential", fail_on_second_call)
    conflict_res = execute_credential_catalog_action(
        ValidatedAction(
            provider="credential_catalog",
            action="credential.collect",
            params={
                "request": {
                    "credential_key": "f6_agent_key",
                    "display_name": "Agent Key Updated",
                    "purpose": "metadata only",
                    "store_target": "sealbox",
                    "fields": [
                        {
                            "name": "username",
                            "kind": "username",
                            "visibility": "metadata_visible",
                            "value_source": "agent_supplied_metadata",
                            "value": "bot-v2",
                        },
                    ],
                }
            },
        ),
        agent_ctx,
        access_gate=gate,
    )
    monkeypatch.setattr(credential_catalog, "active_links_for_credential", real_active)
    assert conflict_res.status == "error"
    assert conflict_res.content.get("error_code") == CREDENTIAL_LINKS_CHECK_UNAVAILABLE
    assert "partial_store_write" not in conflict_res.content
    assert secrets[rec_key] == secret_before

    # 2. Call 2 save_error when _save_catalog_credential raises during metadata-only update.
    real_save = credential_catalog._save_catalog_credential
    monkeypatch.setattr(
        credential_catalog,
        "_save_catalog_credential",
        lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("sqlite busy")),
    )
    save_err_res = execute_credential_catalog_action(
        ValidatedAction(
            provider="credential_catalog",
            action="credential.collect",
            params={
                "request": {
                    "credential_key": "f6_agent_key",
                    "display_name": "Agent Key Updated",
                    "purpose": "metadata only",
                    "store_target": "sealbox",
                    "fields": [
                        {
                            "name": "username",
                            "kind": "username",
                            "visibility": "metadata_visible",
                            "value_source": "agent_supplied_metadata",
                            "value": "bot-v3",
                        },
                    ],
                }
            },
        ),
        agent_ctx,
        access_gate=gate,
    )
    monkeypatch.setattr(credential_catalog, "_save_catalog_credential", real_save)
    assert save_err_res.status == "error"
    assert "partial_store_write" not in save_err_res.content
    assert "after writing to sealbox" not in (save_err_res.error or "").lower()
    assert secrets[rec_key] == secret_before


