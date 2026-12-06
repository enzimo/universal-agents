"""The broker carries its stored credentials through a team transfer, and only for the operator.

The routes run in a real broker app (aiohttp test client) with the file-based
credential backend. API keys the credential catalog keeps in Sealbox use an
in-memory stand-in for the ``sealbox-cli`` program only (``_FakeSealboxCli``);
the catalog, the Sealbox credential source and the transfer code run as in the
broker.
"""

from __future__ import annotations

import base64
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import pytest
from aiohttp.test_utils import TestClient, TestServer

from access_control.caller_tokens import CALLER_GATEWAY, CALLER_MANAGER, CALLER_OPERATOR, agent_caller_label
from secure_tool_broker.defaults import CREDENTIAL_TRANSFER_EXPORT_ROUTE, CREDENTIAL_TRANSFER_IMPORT_ROUTE
from secure_tool_broker.service import SecureToolBrokerService
from transfer_codec.crypto import new_key_derivation, derive_keys
from tests.broker_access_support import BROKER_ROOT, TEST_TEAM, caller_token, open_gate

KEY = derive_keys("correct horse battery staple", new_key_derivation(opslimit=1, memlimit=8192)).encryption_key
KEY_B64 = base64.b64encode(KEY).decode("ascii")
GITHUB_TOKEN = "gho_person_github_token_value"
X_APP = '{"client_id": "team-app", "client_secret": "team-app-secret-value"}'
MODEL_KEY = "sk-team-model-key-value"
BW_SESSION = "bitwarden-session-value"
STORED_API_KEY = "team-api-key-kept-in-sealbox"
ENV_API_KEY = "api-key-from-the-environment"


class _FakeSealboxCli:
    """``sealbox-cli secret set`` and ``secret get``, kept in memory (one per instance's store)."""

    def __init__(self) -> None:
        self.secrets: dict[str, str] = {}

    def __call__(self, args, *, input_text=None, env=None, timeout_seconds=30):
        action, key = list(args[:2]), args[2]
        if action == ["secret", "set"]:
            self.secrets[key] = input_text or ""
            return subprocess.CompletedProcess(args, 0, stdout='{"version": 1}\n', stderr="")
        if action == ["secret", "get"] and key in self.secrets:
            return subprocess.CompletedProcess(args, 0, stdout=json.dumps({"value": self.secrets[key]}), stderr="")
        if action == ["secret", "get"]:
            return subprocess.CompletedProcess(args, 1, stdout="", stderr=f"[SealboxError] secret not found: {key}")
        raise AssertionError(f"unexpected sealbox-cli call: {args}")


def _use_sealbox(fake: _FakeSealboxCli, monkeypatch: pytest.MonkeyPatch) -> None:
    from secure_tool_broker import credential_catalog
    from secure_tool_broker.credential_sources import sealbox as sealbox_source

    for module in (credential_catalog, sealbox_source):
        monkeypatch.setattr(module, "run_sealbox", fake)
        monkeypatch.setattr(module, "sealbox_tenant_environment", lambda **_kwargs: {})
    # Resolved secrets are cached per source and owner; a new store starts empty.
    credential_catalog._SECRET_CACHE.clear()


def _store_team_api_key(
    credential_key: str = "search_api", value: str = STORED_API_KEY, *, item_id: str | None = None
) -> None:
    """Save an API key the way the broker's form does: the value goes into Sealbox."""

    from secure_tool_broker.credential_catalog import collect_credential
    from secure_tool_broker.credential_catalog_store import CredentialOwnerScope

    request = {
        "credential_key": credential_key,
        "display_name": "Search API",
        "store_target": "sealbox",
        "fields": [{"name": "api_key", "kind": "api_key", "visibility": "secret", "value_source": "user_input"}],
    }
    if item_id is not None:
        request["item_id"] = item_id
    result = collect_credential(request, {"api_key": value}, scope=CredentialOwnerScope.team(TEST_TEAM))
    assert result.status == "success", result.error


def _use_store(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Point the broker's credential stores at ``root`` (file backend, own catalog database)."""

    monkeypatch.setenv("SECURE_TOOL_BROKER_CREDENTIAL_STATE_BACKEND_MODE", "files")
    monkeypatch.setenv("SECURE_TOOL_BROKER_CREDENTIAL_CATALOG_DB_PATH", str(root / "credential_catalog.db"))
    monkeypatch.setenv("SECURE_TOOL_BROKER_CREDENTIALS_DIR", str(root / "broker_credentials"))
    monkeypatch.setenv("SECURE_TOOL_BROKER_CREDENTIAL_TEMPLATE_OVERRIDES_PATH", str(root / "credential_template_overrides.yaml"))


def _seed_old_store() -> None:
    from custom_messages.endpoints import EndpointKind
    from secure_tool_broker.credential_catalog import CatalogCredential, CatalogCredentialField, CatalogSourceRef, _save_catalog_credential
    from secure_tool_broker.credential_catalog_store import CredentialOwnerScope
    from secure_tool_broker.credential_state import credential_owner_context
    from secure_tool_broker.credential_state_store import write_credential_state
    from secure_tool_broker.model_keys import ModelKeyStore, PERSON_SCOPE, StoredModelKey, TEAM_SCOPE  # noqa: F401
    from secure_tool_broker.credential_transfer import CredentialOwnerV1, _owner_folder

    assert write_credential_state("github.token", GITHUB_TOKEN, owner_id="usr_ana").status == "success"
    with credential_owner_context(TEST_TEAM, scope_kind="team"):
        assert write_credential_state("x.oauth_client_json", X_APP).status == "success"
    ModelKeyStore(TEST_TEAM, scope=TEAM_SCOPE).save(
        StoredModelKey(
            address="https://api.openai.com/v1",
            kind=EndpointKind.OPENAI,
            key=MODEL_KEY,
            saved_at=datetime(2026, 9, 1, tzinfo=timezone.utc),
            saved_by_person_id="usr_ana",
        )
    )
    # A credential kept in an external password manager travels as references only.
    _save_catalog_credential(
        "vault_api",
        CatalogCredential(
            display_name="Vault API",
            purpose="Reads the team's vault.",
            fields={
                "token": CatalogCredentialField(
                    kind="api_key",
                    resolution_order=[CatalogSourceRef(source="bitwarden", item_id="bw-item-1", field_ref="password")],
                )
            },
        ),
        scope=CredentialOwnerScope.user("usr_ana"),
    )
    folder = _owner_folder(CredentialOwnerV1(kind="person", owner_id="usr_ana"))
    assert folder is not None
    (folder / "bitwarden").mkdir(parents=True, exist_ok=True)
    (folder / "bitwarden" / "session").write_text(BW_SESSION)
    from secure_tool_broker.credential_templates import resolve_template_overrides_path

    resolve_template_overrides_path().write_text("schema_version: 1\ntemplates: {}\n")


def test_later_credential_import_keeps_a_new_sign_in(tmp_path, monkeypatch):
    from secure_tool_broker.credential_state_store import read_credential_state, write_credential_state
    from secure_tool_broker.credential_transfer import import_credentials

    _use_store(tmp_path, monkeypatch)
    assert write_credential_state("github.token", "new-sign-in", owner_id="usr_ana").status == "success"
    result = import_credentials([{"kind": "stored_value", "owner": {"kind": "person", "owner_id": "usr_ana"},
                                  "name": "github.sign_in", "value": "old-sign-in"}], team_id=TEST_TEAM)
    assert not result[0].imported and "kept the current credential" in result[0].reason
    assert read_credential_state("github.token", owner_id="usr_ana") == "new-sign-in"


@pytest.mark.asyncio
async def test_only_the_operator_reaches_the_transfer_routes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _use_store(tmp_path, monkeypatch)
    service = SecureToolBrokerService(token=BROKER_ROOT, access_gate=open_gate())
    body = {"team_id": TEST_TEAM, "person_ids": [], "encryption_key_b64": KEY_B64}
    async with TestClient(TestServer(service.build_app())) as client:
        for label in (CALLER_GATEWAY, CALLER_MANAGER, agent_caller_label("TeamArchitect")):
            headers = {"Authorization": f"Bearer {caller_token(label)}"}
            for route in (CREDENTIAL_TRANSFER_EXPORT_ROUTE, CREDENTIAL_TRANSFER_IMPORT_ROUTE):
                response = await client.post(route, json=body, headers=headers)
                assert response.status == 403, (label, route)
        operator = {"Authorization": f"Bearer {caller_token(CALLER_OPERATOR)}"}
        assert (await client.post(CREDENTIAL_TRANSFER_EXPORT_ROUTE, json=body, headers=operator)).status == 200
        # The operator reaches nothing else.
        assert (await client.get("/v1/tools", headers=operator)).status == 403
        assert (await client.post("/v1/people/credentials/delete", json={}, headers=operator)).status == 403
        other_team = {**body, "team_id": "another-team"}
        assert (await client.post(CREDENTIAL_TRANSFER_EXPORT_ROUTE, json=other_team, headers=operator)).status == 403


@pytest.mark.asyncio
async def test_credentials_round_trip_through_the_broker_without_values_leaving_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog
) -> None:
    from secure_tool_broker.credential_catalog import load_catalog
    from secure_tool_broker.credential_catalog_store import CredentialOwnerScope
    from secure_tool_broker.credential_state import credential_owner_context
    from secure_tool_broker.credential_state_store import read_credential_state
    from secure_tool_broker.credential_transfer import CredentialOwnerV1, _owner_folder
    from secure_tool_broker.model_keys import TEAM_SCOPE, ModelKeyStore

    operator = {"Authorization": f"Bearer {caller_token(CALLER_OPERATOR)}"}
    _use_store(tmp_path / "old", monkeypatch)
    _seed_old_store()
    service = SecureToolBrokerService(token=BROKER_ROOT, access_gate=open_gate())
    async with TestClient(TestServer(service.build_app())) as client:
        exported = await client.post(
            CREDENTIAL_TRANSFER_EXPORT_ROUTE,
            json={"team_id": TEST_TEAM, "person_ids": ["usr_ana"], "encryption_key_b64": KEY_B64},
            headers=operator,
        )
        reply = await exported.json()
    text = json.dumps(reply)
    for secret in (GITHUB_TOKEN, "team-app-secret-value", MODEL_KEY, BW_SESSION):
        assert secret not in text, "only ciphertext leaves the broker"
    assert reply["record_count"] == 6

    _use_store(tmp_path / "new", monkeypatch)
    async with TestClient(TestServer(service.build_app())) as client:
        imported = await client.post(
            CREDENTIAL_TRANSFER_IMPORT_ROUTE,
            json={"team_id": TEST_TEAM, "encryption_key_b64": KEY_B64, "ciphertext_b64": reply["ciphertext_b64"]},
            headers=operator,
        )
        result = await imported.json()
        wrong_key = await client.post(
            CREDENTIAL_TRANSFER_IMPORT_ROUTE,
            json={
                "team_id": TEST_TEAM,
                "encryption_key_b64": base64.b64encode(b"x" * 32).decode(),
                "ciphertext_b64": reply["ciphertext_b64"],
            },
            headers=operator,
        )
    assert wrong_key.status == 400
    assert all(outcome["imported"] for outcome in result["outcomes"]), result
    assert {outcome["key"] for outcome in result["outcomes"]} == {
        "team/stored_value/x.team_app",
        "team/model_key/https://api.openai.com/v1",
        "person:usr_ana/stored_value/github.sign_in",
        "person:usr_ana/catalog_entry/vault_api",
        "person:usr_ana/owner_file/bitwarden/session",
        "team/template_overrides/credential_template_overrides",
    }
    assert GITHUB_TOKEN not in json.dumps(result) and GITHUB_TOKEN not in caplog.text

    assert read_credential_state("github.token", owner_id="usr_ana") == GITHUB_TOKEN
    with credential_owner_context(TEST_TEAM, scope_kind="team"):
        assert read_credential_state("x.oauth_client_json") == X_APP
    [entry] = ModelKeyStore(TEST_TEAM, scope=TEAM_SCOPE).entries()
    assert (entry.address, entry.key, entry.saved_by_person_id) == ("https://api.openai.com/v1", MODEL_KEY, "usr_ana")
    vault = load_catalog(scope=CredentialOwnerScope.user("usr_ana")).credentials["vault_api"]
    assert vault.fields["token"].resolution_order[0].item_id == "bw-item-1"
    folder = _owner_folder(CredentialOwnerV1(kind="person", owner_id="usr_ana"))
    assert folder is not None and (folder / "bitwarden" / "session").read_text() == BW_SESSION
    assert oct((folder / "bitwarden" / "session").stat().st_mode & 0o777) == "0o600"
    assert (tmp_path / "new" / "credential_template_overrides.yaml").read_text() == "schema_version: 1\ntemplates: {}\n"


@pytest.mark.asyncio
async def test_api_keys_kept_in_sealbox_move_with_the_transfer(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog) -> None:
    from secure_tool_broker.credential_catalog import ResolvedCredentialField, resolve_secret_field
    from secure_tool_broker.credential_catalog_store import CredentialOwnerScope

    operator = {"Authorization": f"Bearer {caller_token(CALLER_OPERATOR)}"}
    monkeypatch.setenv("TEAM_INSTANCE_NAME", "transfer-test")
    _use_store(tmp_path / "old", monkeypatch)
    _use_sealbox(_FakeSealboxCli(), monkeypatch)
    _store_team_api_key()
    service = SecureToolBrokerService(token=BROKER_ROOT, access_gate=open_gate())
    async with TestClient(TestServer(service.build_app())) as client:
        exported = await client.post(
            CREDENTIAL_TRANSFER_EXPORT_ROUTE,
            json={"team_id": TEST_TEAM, "person_ids": [], "encryption_key_b64": KEY_B64},
            headers=operator,
        )
        assert exported.status == 200, await exported.text()
        reply = await exported.json()
    assert STORED_API_KEY not in json.dumps(reply), "only ciphertext leaves the broker"

    _use_store(tmp_path / "new", monkeypatch)
    new_sealbox = _FakeSealboxCli()
    _use_sealbox(new_sealbox, monkeypatch)
    async with TestClient(TestServer(service.build_app())) as client:
        imported = await client.post(
            CREDENTIAL_TRANSFER_IMPORT_ROUTE,
            json={"team_id": TEST_TEAM, "encryption_key_b64": KEY_B64, "ciphertext_b64": reply["ciphertext_b64"]},
            headers=operator,
        )
        outcomes = {outcome["key"]: outcome for outcome in (await imported.json())["outcomes"]}
    assert outcomes["team/catalog_entry/search_api"]["imported"], outcomes
    assert list(new_sealbox.secrets.values()) == [STORED_API_KEY]
    resolved = resolve_secret_field("search_api", "api_key", scope=CredentialOwnerScope.team(TEST_TEAM))
    assert isinstance(resolved, ResolvedCredentialField)
    assert (resolved.value, resolved.source) == (STORED_API_KEY, "sealbox")
    assert STORED_API_KEY not in caplog.text
