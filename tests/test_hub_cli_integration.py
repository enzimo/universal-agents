"""CLI boundaries exercised through catalog resolution and real child processes.

X and Hugging Face actions carry no account selector: the broker's access gate
chooses the account link (the person's own first, then the team's) and the
executor reads the linked credential from that owner's catalog.
"""

import json
import sys

import pytest
from aiohttp.test_utils import TestClient, TestServer

from custom_messages.contracts.access_v2 import AccountLinkV1, LinkOwnerKind
from secure_tool_broker import credential_catalog as catalog
from secure_tool_broker import hub_cli_executor as executor
from secure_tool_broker import xurl_executor
from secure_tool_broker.credential_catalog_store import CredentialOwnerScope
from secure_tool_broker.credential_state import (
    broker_credential_file,
    credential_owner_context,
)
from secure_tool_broker.access_gate import REASON_ACCOUNT_LINK_MISSING
from secure_tool_broker.executors import execute_validated_action
from secure_tool_broker.service import SecureToolBrokerService
from secure_tools.basic_providers import register_builtin_providers
from secure_tools.hub_providers import hub_cli_providers
from secure_tools.providers import ToolContext
from secure_tools.registry import get_provider
from tests.broker_access_support import (
    BROKER_ROOT,
    TEST_TEAM,
    access_store,
    account_link,
    agent_context,
    caller_headers,
    linked_gate,
    store_account_link,
)

TOOL_IDS = {"xurl": "cli:x", "huggingface": "cli:huggingface"}

OAUTH = json.dumps(
    {
        "client_id": "client-canary",
        "client_secret": "secret-canary",
        "username": "example",
        "access_token": "access-canary",
        "refresh_token": "refresh-canary",
        "expiration_time": 4000000000,
    }
)


@pytest.fixture
def broker(tmp_path, monkeypatch):
    monkeypatch.setenv(
        "SECURE_TOOL_BROKER_CREDENTIAL_CATALOG_DB_PATH", str(tmp_path / "catalog.db")
    )
    monkeypatch.setenv("SECURE_TOOL_BROKER_CREDENTIALS_DIR", str(tmp_path / "private"))
    monkeypatch.setenv("SECURE_TOOL_BROKER_CREDENTIAL_STATE_BACKEND_MODE", "files")
    monkeypatch.setenv("HF_TOKEN", "ambient-hf-canary")
    monkeypatch.setenv("CLIENT_SECRET", "ambient-x-canary")
    calls = []

    class Source:
        def get_secret(self, request):
            calls.append(request)
            return OAUTH if request.ref.item_id == "x-token" else "hf-token-canary"

    monkeypatch.setattr(catalog, "get_credential_source", lambda name: Source())
    for user in ["alice", "bob"]:
        credentials = {}
        for key, field, item in [
            ("x", "oauth_json", "x-token"),
            ("hf", "api_token", "hf-token"),
        ]:
            credentials[key] = catalog.CatalogCredential(
                display_name=key,
                purpose="Test",
                fields={
                    field: catalog.CatalogCredentialField(
                        resolution_order=[
                            catalog.CatalogSourceRef(
                                source="sealbox", item_id=item, field_ref="value"
                            )
                        ],
                    )
                },
            )
        catalog.save_catalog(
            catalog.CredentialCatalog(credentials=credentials),
            scope=CredentialOwnerScope.user(user),
        )
    binary = tmp_path / "cli"
    binary.write_text(
        f"#!{sys.executable}\n"
        + """
import json, os, sys
from pathlib import Path
import yaml
assert "CLIENT_SECRET" not in os.environ
home = Path(os.environ["HOME"])
if "token" in sys.argv:
    assert "HF_TOKEN" not in os.environ
    path = home / ".xurl/auth.yml"
    data = yaml.safe_load(path.read_text())
    token = data["apps"]["ua"]["oauth2_tokens"]["example"]["oauth2"]
    token["access_token"] += "-rotated"
    path.write_text(yaml.safe_dump(data))
    print(token["access_token"])
elif "/2/tweets" in sys.argv:
    assert "HF_TOKEN" not in os.environ
    print(json.dumps({"data": {"id": "12345"}}))
elif "/2/users/me" in sys.argv:
    print(json.dumps({"data": {"id": "54321", "username": "example"}}))
else:
    assert os.environ["HF_TOKEN"] == "hf-token-canary"
    print(json.dumps({"user": "example", "token": "hf-token-canary"}))
"""
    )
    binary.chmod(0o755)
    monkeypatch.setattr(executor.shutil, "which", lambda name: str(binary))
    register_builtin_providers()
    return tmp_path, calls


def person_link(provider: str, credential_key: str, user: str = "alice") -> AccountLinkV1:
    return account_link(TOOL_IDS[provider], credential_key, owner_id=user)


def invoke(provider, action, user="alice", credential_key=None, link=None, **params):
    """Run an action with the account link the broker's gate would have chosen.

    ``credential_key`` is shorthand for the user's own link to that credential.
    """

    if link is None and credential_key is not None:
        link = person_link(provider, credential_key, user)
    validated = get_provider(provider).validate(action, params)
    return execute_validated_action(
        validated,
        ToolContext(canonical_user_id=user, principal_type="user", account_link=link),
    )


def test_sealbox_catalog_hydration_is_owner_scoped_and_does_not_expose_tokens(
    broker, caplog
):
    root, calls = broker
    result = invoke("huggingface", "auth.status", credential_key="hf")
    assert result.status == "success", result
    assert result.content == {"authenticated": True, "username": "example"}
    assert calls[-1].owner_scope_kind == "user"
    assert calls[-1].owner_id == "alice"
    assert "canary" not in repr(result) + caplog.text
    assert not list((root / "private").rglob("invocation-*"))


def test_x_refresh_survives_new_invocations_and_isolated_users(broker, caplog):
    first = invoke("xurl", "post.create", credential_key="x", text="hello")
    assert first.status == "success", first
    assert first.content["post_id"] == "12345"
    assert invoke("xurl", "auth.status", credential_key="x").status == "success"
    assert (
        invoke("xurl", "auth.status", user="bob", credential_key="x").status
        == "success"
    )
    for user, suffix in [("alice", "-rotated-rotated"), ("bob", "-rotated")]:
        with credential_owner_context(user):
            path = broker_credential_file("xurl", "sessions.json")
            state = json.loads(path.read_text())
            token = state["x"]["store"]["apps"]["ua"]["oauth2_tokens"]["example"][
                "oauth2"
            ]["access_token"]
            assert token == "access-canary" + suffix
            assert path.stat().st_mode & 0o777 == 0o600
    assert "canary" not in caplog.text + repr(first)


@pytest.mark.parametrize(
    "params",
    [
        # Requests cannot pick an account; the gate's account link does.
        {"credential_key": "x"},
        {"credential_binding_id": "credential_binding_secret-canary"},
        {"token": "secret-canary"},
        {"owner_id": "bob"},
    ],
)
def test_invalid_or_secret_parameters_are_rejected_without_echo(params):
    with pytest.raises(ValueError) as error:
        hub_cli_providers()[0].validate("auth.status", params)
    assert "secret-canary" not in str(error.value)


@pytest.mark.parametrize(
    "filename",
    [
        "../token",
        "/etc/passwd",
        "x/../token",
        "-token",
        "a\\b",
        "a//b",
        "*.json",
        ".cache/huggingface/token",
    ],
)
def test_broker_paths_cannot_select_local_files(filename):
    with pytest.raises(ValueError):
        hub_cli_providers()[1].validate(
            "file.download",
            {
                "repo_id": "org/repo",
                "revision": "a" * 40,
                "filename": filename,
            },
        )


def save_team_credentials(team_id: str = TEST_TEAM) -> None:
    """The team's own X and Hugging Face credentials (same test source)."""

    catalog.save_catalog(
        catalog.CredentialCatalog(
            credentials={
                key: catalog.CatalogCredential(
                    display_name=f"team {key}",
                    purpose="Test",
                    fields={
                        field: catalog.CatalogCredentialField(
                            resolution_order=[
                                catalog.CatalogSourceRef(
                                    source="sealbox", item_id=item, field_ref="value"
                                )
                            ],
                        )
                    },
                )
                for key, field, item in [
                    ("team_x", "oauth_json", "x-token"),
                    ("team_hf", "api_token", "hf-token"),
                ]
            }
        ),
        scope=CredentialOwnerScope.team(team_id),
    )


@pytest.mark.parametrize(
    ("provider", "action", "params", "code"),
    [
        # Hugging Face uses only account links.
        ("huggingface", "auth.status", {}, REASON_ACCOUNT_LINK_MISSING),
        # X: no sign-in for the person (x_sign_in) and no team link.
        ("xurl", "post.create", {"text": "hello"}, "x_account_missing"),
    ],
)
def test_missing_account_is_refused_before_any_secret_resolution(broker, monkeypatch, provider, action, params, code):
    from unittest.mock import Mock

    execute = Mock()
    monkeypatch.setattr(xurl_executor, "execute_xurl", execute)
    before = len(broker[1])

    result = invoke(provider, action, **params)

    assert result.status == "error"
    assert result.content["error_code"] == code
    assert len(broker[1]) == before, "no credential was read"
    execute.assert_not_called()


@pytest.mark.asyncio
async def test_broker_app_uses_the_persons_link_then_the_teams_and_refuses_without_one(
    broker, tmp_path, monkeypatch
):
    _root, calls = broker
    # Every read reaches the source, so ``calls`` shows whose credential was used.
    monkeypatch.setenv("SECURE_TOOL_BROKER_SECRET_CACHE_TTL_SECONDS", "0")
    save_team_credentials()
    links = access_store(tmp_path / "access.db")
    service = SecureToolBrokerService(token=BROKER_ROOT, access_gate=linked_gate(links))

    def status_request(person: str) -> dict:
        return {
            "provider": "huggingface",
            "action": "auth.status",
            "params": {},
            "reason": "Check the linked Hugging Face account.",
            "context": agent_context(person),
        }

    async with TestClient(TestServer(service.build_app())) as client:

        async def check(person: str):
            response = await client.post(
                "/v1/tools/huggingface",
                headers=caller_headers(),
                json=status_request(person),
            )
            return response.status, json.loads(await response.text())

        missing_status, missing = await check("alice")
        assert missing_status == 403
        assert missing["reason_code"] == REASON_ACCOUNT_LINK_MISSING
        assert missing["tool_id"] == "cli:huggingface"
        assert "account link" in missing["next_step"]
        assert not calls, "a refused request reads no credential"

        store_account_link(
            links,
            "cli:huggingface",
            "team_hf",
            owner_kind=LinkOwnerKind.TEAM,
            owner_id=TEST_TEAM,
        )
        team_status, team = await check("alice")
        assert (team_status, team["status"]) == (200, "success"), team
        assert (calls[-1].owner_scope_kind, calls[-1].owner_id) == ("team", TEST_TEAM)

        store_account_link(links, "cli:huggingface", "hf", owner_id="alice")
        own_status, own = await check("alice")
        assert (own_status, own["status"]) == (200, "success"), own
        assert (calls[-1].owner_scope_kind, calls[-1].owner_id) == ("user", "alice")

        # Bob has no link of his own, so the team's account is used for him.
        bob_status, _bob = await check("bob")
        assert bob_status == 200
        assert (calls[-1].owner_scope_kind, calls[-1].owner_id) == ("team", TEST_TEAM)

        # A request cannot choose an account.
        chosen = await client.post(
            "/v1/tools/huggingface",
            headers=caller_headers(),
            json={**status_request("bob"), "params": {"credential_key": "hf"}},
        )
        assert chosen.status == 400
