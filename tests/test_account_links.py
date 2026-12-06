"""Account links: the store, the broker's choice of link, the labeled form, and use.

An account link chooses which stored credential a tool uses for the team or for
one person; it grants nothing. These tests use the real broker app, the real
SQLite access store and the file-backed credential catalog.
"""

from __future__ import annotations

import json
import logging
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import pytest
from aiohttp.test_utils import TestClient, TestServer

from access_catalog.catalog import CatalogSource
from access_control.caller_tokens import CALLER_MANAGER, BrokerCaller
from custom_messages.contracts.access_v2 import (
    AccessLevel,
    AccountLinkRequestV1,
    AccountLinkStatus,
    AccountLinkV1,
    CredentialInjectionV1,
    GrantV1,
    InjectionPlacement,
    LinkOwnerKind,
    LinkPurpose,
    SubjectKind,
    SubjectRefV1,
    TargetRefV1,
)
from secure_tool_broker import credential_catalog
from secure_tool_broker.access_gate import REASON_ACCOUNT_LINK_MISSING, BrokerAccessGate
from secure_tool_broker.account_links import (
    CREDENTIAL_SOURCE_FIELD,
    NEW_CREDENTIAL,
    NEW_FIELD_PREFIX,
    AccountLinkRefused,
    LinkChoice,
    link_account,
)
from secure_tool_broker.credential_catalog import (
    CatalogCredential,
    CatalogCredentialField,
    CatalogSourceRef,
    CredentialCatalog,
    load_catalog,
    save_catalog,
)
from secure_tool_broker.credential_catalog_store import CredentialOwnerScope
from secure_tool_broker.credential_sources import sealbox as sealbox_source
from secure_tool_broker.service import SecureToolBrokerService
from storage.access_repository import AccessRepository
from storage.config import resolve_storage_settings
from tests.broker_access_support import (
    BROKER_ROOT,
    TEST_TEAM,
    agent_context,
    broker_authority_verifier,
    caller_headers,
    gateway_headers,
)

NOW = datetime(2026, 9, 24, 12, 0, tzinfo=timezone.utc)
PORTAINER_TOOL = """
tools:
  - tool_id: http:portainer
    display_name: Portainer
    account: linked_credential
    hosts: [portainer.example.test]
    credential_injections:
      - {placement: header, name: X-API-Key, field: api_token}
    routes:
      - {name: stacks.restart, method: POST, path: '/api/stacks/{id}/restart', level: write}
"""


@pytest.fixture(autouse=True)
def _isolated_credentials(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SECURE_TOOL_BROKER_CREDENTIAL_CATALOG_DB_PATH", str(tmp_path / "credential_catalog.db"))
    monkeypatch.setattr(credential_catalog, "sealbox_tenant_environment", lambda **_kwargs: {})
    monkeypatch.setenv("SECURE_TOOL_BROKER_CREDENTIAL_STATE_BACKEND_MODE", "files")
    monkeypatch.setenv("SECURE_TOOL_BROKER_CREDENTIALS_DIR", str(tmp_path / "broker_credentials"))


@pytest.fixture
def world(tmp_path: Path):
    tools = tmp_path / "instance" / "control" / "access" / "tools"
    tools.mkdir(parents=True)
    (tools / "portainer.yaml").write_text(PORTAINER_TOOL, encoding="utf-8")
    store = AccessRepository(
        resolve_storage_settings({"backend": "sqlite", "sqlite": {"path": str(tmp_path / "access.db")}})
    )
    gate = BrokerAccessGate(
        catalogs=CatalogSource(tmp_path / "instance"),
        verifier=broker_authority_verifier(),
        team_id=TEST_TEAM,
        access=None,
        links=store,
    )
    return gate, store


@pytest.fixture
def sealbox(monkeypatch: pytest.MonkeyPatch) -> dict[str, str]:
    """An in-memory Sealbox, the broker's default credential store.

    ``secret set`` keeps the value sent on standard input and ``secret get``
    returns it, so a credential typed into the form can be read back when a
    later request needs it. The returned dict is what the store holds.
    """

    held: dict[str, str] = {}

    def run(args, *, input_text=None, env=None, timeout_seconds=30):
        verb, key = list(args[:2]), args[2]
        if verb == ["secret", "set"]:
            held[key] = input_text or ""
            return subprocess.CompletedProcess(["sealbox-cli", *args], 0, stdout='{"version":1}\n', stderr="")
        if verb == ["secret", "get"] and key in held:
            return subprocess.CompletedProcess(["sealbox-cli", *args], 0, stdout=json.dumps({"value": held[key]}), stderr="")
        return subprocess.CompletedProcess(["sealbox-cli", *args], 1, stdout="", stderr=f"[SealboxError] secret not found: {key}")

    monkeypatch.delenv("SECURE_TOOL_BROKER_DEFAULT_CREDENTIAL_WRITE_SOURCE", raising=False)
    monkeypatch.setenv("SECURE_TOOL_BROKER_SECRET_CACHE_TTL_SECONDS", "0")
    monkeypatch.setattr(credential_catalog, "run_sealbox", run)
    monkeypatch.setattr(sealbox_source, "run_sealbox", run)
    monkeypatch.setattr(sealbox_source, "sealbox_tenant_environment", lambda **_kwargs: {})
    return held


def token_credential(
    item_id: str,
    *,
    field: str = "api_token",
    name: str = "Token",
    source: str = "sealbox",
) -> CatalogCredential:
    return CatalogCredential(
        display_name=name,
        purpose="Tests account links.",
        fields={
            field: CatalogCredentialField(
                kind="token",
                visibility="secret",
                resolution_order=[CatalogSourceRef(source=source, item_id=item_id, field_ref="value")],
            )
        },
    )


def save_credentials(scope: CredentialOwnerScope, **credentials: CatalogCredential) -> None:
    """Replace the owner's stored credentials with these (save_catalog replaces the scope)."""

    save_catalog(CredentialCatalog(credentials=credentials), scope=scope)


def link(
    store: AccessRepository,
    owner_kind: LinkOwnerKind,
    owner_id: str,
    key: str,
    tool_id: str = "http:portainer",
    *,
    injections: tuple[CredentialInjectionV1, ...] | None = None,
    ensure_catalog_entry: bool = True,
):
    from secure_tool_broker.credential_catalog_store import CredentialCatalogStore, resolve_catalog_db_path

    if ensure_catalog_entry:
        scope = (
            CredentialOwnerScope.team(owner_id)
            if owner_kind is LinkOwnerKind.TEAM
            else CredentialOwnerScope.user(owner_id)
        )
        catalog_store = CredentialCatalogStore(resolve_catalog_db_path())
        if catalog_store.load_credential(scope, key) is None:
            catalog_store.put_credential(
                scope,
                key,
                token_credential("TEST_LINK_ENV").model_dump(mode="json", exclude_none=True),
            )
    resolved_injections = injections
    if resolved_injections is None:
        resolved_injections = (
            (CredentialInjectionV1(placement=InjectionPlacement.HEADER, name="X-API-Key", field="api_token"),)
            if tool_id == "http:portainer"
            else ()
        )
    return store.create_link(
        AccountLinkV1(
            link_id=f"account_link_{owner_kind.value}_{key}",
            team_id=TEST_TEAM,
            tool_id=tool_id,
            owner_kind=owner_kind,
            owner_id=owner_id,
            credential_key=key,
            injections=resolved_injections,
            created_by=SubjectRefV1(kind=SubjectKind.USER, id="user-1"),
            created_at_utc=NOW,
        )
    )


# -- store and choice ----------------------------------------------------------------


def test_the_persons_own_link_wins_over_the_teams(world) -> None:
    gate, store = world
    team = link(store, LinkOwnerKind.TEAM, TEST_TEAM, "team_key")
    assert gate.account_link_for("http:portainer", "user-1") == team
    own = link(store, LinkOwnerKind.PERSON, "user-1", "own_key")
    assert gate.account_link_for("http:portainer", "user-1") == own
    assert gate.account_link_for("http:portainer", "user-2") == team


def test_a_linked_credential_tool_without_a_link_is_refused(world) -> None:
    gate, _store = world
    result = gate.check_broker_action(
        BrokerCaller(CALLER_MANAGER),
        "secure_requests",
        "get",
        {"url": "https://portainer.example.test/api/stacks"},
        agent_context(),
    )

    assert not result.allowed and result.reason_code == REASON_ACCOUNT_LINK_MISSING
    assert "http:portainer" in result.next_step


# -- the broker form ---------------------------------------------------------------


def link_request(owner_kind: str = "person", roles: tuple[str, ...] = ("member",), request_id: str = "req-1") -> dict:
    return AccountLinkRequestV1(
        request_id=request_id,
        team_id=TEST_TEAM,
        tool_id="http:portainer",
        owner_kind=LinkOwnerKind(owner_kind),
        person_id="user-1",
        person_roles=roles,
        reason="Restart stacks after deploys.",
    ).model_dump(mode="json")


@pytest.mark.asyncio
async def test_team_links_need_an_administrator_and_only_the_gateway_opens_forms(world) -> None:
    gate, _store = world
    service = SecureToolBrokerService(token=BROKER_ROOT, access_gate=gate)
    async with TestClient(TestServer(service.build_app())) as client:
        member = await client.post(
            "/v1/account-link/sessions", headers=gateway_headers(), json=link_request("team", ("member",))
        )
        member_text = await member.text()
        agent = await client.post("/v1/account-link/sessions", headers=caller_headers(), json=link_request())
        admin = await client.post(
            "/v1/account-link/sessions", headers=gateway_headers(), json=link_request("team", ("admin",), "req-2")
        )
        reused = await client.post(
            "/v1/account-link/sessions",
            headers=gateway_headers(),
            json={**link_request("team", ("admin",), "req-2"), "reason": "different"},
        )

    assert member.status == 403
    assert "account_link_team_admin_required" in member_text
    assert agent.status == 403
    assert admin.status == 200
    assert reused.status == 409


# -- adding a new credential in the form ------------------------------------------------


def new_credential_form(value: str) -> dict[str, str]:
    return {CREDENTIAL_SOURCE_FIELD: NEW_CREDENTIAL, f"{NEW_FIELD_PREFIX}api_token": value, "confirm": "yes"}


class _PortainerResponse:
    status = 200
    headers = {"Content-Type": "application/json"}

    def read(self, _limit: int) -> bytes:
        return b'{"stacks": []}'


def agent_web_request() -> dict:
    return {
        "provider": "secure_requests",
        "action": "get",
        "params": {"url": "https://portainer.example.test/api/stacks"},
        "reason": "list stacks",
        "context": agent_context(task_id="task-1"),
    }


def test_a_member_cannot_store_or_link_a_credential_for_the_team(world, sealbox) -> None:
    """The broker refuses a member's team form when it is opened (see the admin test above);
    the check runs again before anything is stored."""

    gate, store = world
    member = AccountLinkRequestV1.model_validate(link_request("team", ("member",)))

    with pytest.raises(AccountLinkRefused) as refused:
        link_account(store, gate.catalog, member, LinkChoice(new_values={"api_token": "member-secret"}), now=NOW)

    assert refused.value.reason_code == "account_link_team_admin_required"
    assert sealbox == {} and store.list_links(TEST_TEAM, purpose=None) == []
    assert load_catalog(scope=CredentialOwnerScope.team(TEST_TEAM)).credentials == {}


def agent_type_grant(grant_id: str, agent_type: str, target: TargetRefV1, **extra) -> GrantV1:
    return GrantV1(
        grant_id=grant_id,
        team_id=TEST_TEAM,
        subject=SubjectRefV1(kind=SubjectKind.AGENT_TYPE, id=f"{TEST_TEAM}/{agent_type}"),
        target=target,
        level=AccessLevel.WRITE,
        granted_by=SubjectRefV1(kind=SubjectKind.USER, id="user-1"),
        created_at_utc=NOW,
        **extra,
    )


# -- use -----------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_web_requests_carry_the_linked_credential_only_in_the_linked_header(world, sealbox, monkeypatch) -> None:
    gate, store = world
    sealbox["PORTAINER_TOKEN"] = "portainer-secret"
    save_credentials(CredentialOwnerScope.team(TEST_TEAM), team_portainer=token_credential("PORTAINER_TOKEN"))
    link(store, LinkOwnerKind.TEAM, TEST_TEAM, "team_portainer")
    sent: list = []

    class Response:
        status = 200
        headers = {"Content-Type": "application/json"}

        def read(self, _limit: int) -> bytes:
            return b'{"echo": "portainer-secret"}'

    def fake_send(request, *, timeout):
        sent.append(request)
        return Response()

    monkeypatch.setattr("secure_tool_broker.credential_catalog._send_api_request", fake_send)
    service = SecureToolBrokerService(token=BROKER_ROOT, access_gate=gate)
    body = {
        "provider": "secure_requests",
        "action": "get",
        "params": {"url": "https://portainer.example.test/api/stacks"},
        "reason": "list stacks",
        "context": agent_context(task_id="task-1"),
    }
    async with TestClient(TestServer(service.build_app())) as client:
        response = await client.post("/v1/tools/secure_requests", headers=caller_headers(), json=body)
        payload = await response.json()
        placeholder = await client.post(
            "/v1/tools/secure_requests",
            headers=caller_headers(),
            json={**body, "params": {**body["params"], "headers": {"X-Other": "${PORTAINER_TOKEN}"}}},
        )
        placeholder_payload = await placeholder.json()

    assert response.status == 200 and payload["status"] == "success", payload
    assert len(sent) == 1 and sent[0].get_header("X-api-key") == "portainer-secret"
    assert "portainer-secret" not in str(payload)
    assert payload["content"]["account_link_id"] == "account_link_team_team_portainer"
    assert placeholder_payload["content"]["error_code"] == "api_request_placeholders_unsupported"


@pytest.mark.asyncio
async def test_gated_web_request_requires_gate_link_sends_both_credentials_when_private_and_redacts_both(
    tmp_path: Path, sealbox, monkeypatch
) -> None:
    from access_catalog.catalog import CatalogSource
    from access_control.account_sharing import TeamAccountSharing
    from custom_messages.contracts.access_v2 import AccountSharing
    from secure_tool_broker.access_gate import REASON_GATE_LINK_MISSING

    instance_root = tmp_path / "instance"
    tools_dir = instance_root / "control" / "access" / "tools"
    tools_dir.mkdir(parents=True)
    (tools_dir / "proposed-gitea.yaml").write_text(
        """
tools:
  - tool_id: http:gitea
    display_name: Gitea
    account: linked_credential
    hosts: [gitea.example.com]
    credential_injections:
      - placement: header
        name: Authorization
        field: api_token
        template: "token {value}"
    gate_injections:
      - placement: header
        name: CF-Access-Client-Secret
        field: client_secret
    routes:
      - name: repos.read
        method: GET
        path: /api/**
        level: read
""",
        encoding="utf-8",
    )
    store = AccessRepository(
        resolve_storage_settings({"backend": "sqlite", "sqlite": {"path": str(tmp_path / "access.db")}})
    )
    catalogs = CatalogSource(instance_root)
    gate = BrokerAccessGate(
        catalogs=catalogs,
        verifier=broker_authority_verifier(),
        team_id=TEST_TEAM,
        access=None,
        links=store,
    )
    monkeypatch.setenv("SECURE_TOOL_BROKER_CREDENTIAL_CATALOG_DB_PATH", str(tmp_path / "catalog.db"))
    sealbox["GITEA_USER_TOKEN"] = "alice-gitea-secret"
    sealbox["GITEA_GATE_SECRET"] = "team-cf-gate-secret"
    save_credentials(CredentialOwnerScope.user("user-1"), alice_gitea=token_credential("GITEA_USER_TOKEN"))
    save_credentials(
        CredentialOwnerScope.team(TEST_TEAM),
        team_gitea_gate=token_credential("GITEA_GATE_SECRET", field="client_secret"),
    )
    tool = catalogs.current().tools["http:gitea"]
    TeamAccountSharing(store, TEST_TEAM).choose_tool(tool, AccountSharing.PRIVATE, by="user-1")
    store.create_link(
        AccountLinkV1(
            link_id="account_link_person_gitea",
            team_id=TEST_TEAM,
            tool_id="http:gitea",
            owner_kind=LinkOwnerKind.PERSON,
            owner_id="user-1",
            purpose=LinkPurpose.ACCOUNT,
            credential_key="alice_gitea",
            injections=tool.credential_injections,
            created_by=SubjectRefV1(kind=SubjectKind.USER, id="user-1"),
            created_at_utc=NOW,
        )
    )

    sent: list = []

    class Response:
        status = 200
        headers = {"Content-Type": "application/json"}

        def read(self, _limit: int) -> bytes:
            return b'{"token": "alice-gitea-secret", "gate": "team-cf-gate-secret"}'

    def fake_send(request, *, timeout):
        sent.append(request)
        return Response()

    monkeypatch.setattr("secure_tool_broker.credential_catalog._send_api_request", fake_send)
    service = SecureToolBrokerService(token=BROKER_ROOT, access_gate=gate)
    body = {
        "provider": "secure_requests",
        "action": "get",
        "params": {"url": "https://gitea.example.com/api/v1/repos"},
        "reason": "list repos",
        "context": agent_context(task_id="task-gate-1"),
    }

    async with TestClient(TestServer(service.build_app())) as client:
        # Without a gate link: refused before sending, naming /link http:gitea gate.
        missing_resp = await client.post("/v1/tools/secure_requests", headers=caller_headers(), json=body)
        missing_payload = json.loads(await missing_resp.text())
        assert missing_resp.status == 403
        assert missing_payload["reason_code"] == REASON_GATE_LINK_MISSING
        assert "/link http:gitea gate" in missing_payload["next_step"]
        assert sent == []

        # Link the team gate credential: even with PRIVATE account sharing, both headers are sent and redacted.
        store.create_link(
            AccountLinkV1(
                link_id="account_link_team_gitea_gate",
                team_id=TEST_TEAM,
                tool_id="http:gitea",
                owner_kind=LinkOwnerKind.TEAM,
                owner_id=TEST_TEAM,
                purpose=LinkPurpose.GATE,
                credential_key="team_gitea_gate",
                injections=tool.gate_injections,
                created_by=SubjectRefV1(kind=SubjectKind.USER, id="user-1"),
                created_at_utc=NOW,
            )
        )
        ok_resp = await client.post("/v1/tools/secure_requests", headers=caller_headers(), json=body)
        ok_payload = await ok_resp.json()
        assert ok_resp.status == 200 and ok_payload["status"] == "success", ok_payload
        assert len(sent) == 1
        sent_headers = {key.lower(): value for key, value in sent[0].header_items()}
        assert sent_headers["authorization"] == "token alice-gitea-secret"
        assert sent_headers["cf-access-client-secret"] == "team-cf-gate-secret"
        assert "alice-gitea-secret" not in str(ok_payload)
        assert "team-cf-gate-secret" not in str(ok_payload)
        assert ok_payload["content"]["account_link_id"] == "account_link_person_gitea"
        assert ok_payload["content"]["gate_link_id"] == "account_link_team_gitea_gate"

        # Agent-supplied gate header is refused without reaching the network.
        spoof_resp = await client.post(
            "/v1/tools/secure_requests",
            headers=caller_headers(),
            json={
                **body,
                "params": {**body["params"], "headers": {"CF-Access-Client-Secret": "agent-value"}},
            },
        )
        spoof_payload = await spoof_resp.json()
        assert spoof_payload["status"] == "error"
        assert spoof_payload["content"]["error_code"] == "api_request_header_reserved"
        assert len(sent) == 1


def test_team_account_and_gate_links_coexist_and_replace_independently(world) -> None:
    import sqlite3

    _gate, store = world
    team_account = link(store, LinkOwnerKind.TEAM, TEST_TEAM, "team_account_key")
    team_gate = store.create_link(
        AccountLinkV1(
            link_id="account_link_team_gate_1",
            team_id=TEST_TEAM,
            tool_id="http:portainer",
            owner_kind=LinkOwnerKind.TEAM,
            owner_id=TEST_TEAM,
            purpose=LinkPurpose.GATE,
            credential_key="gate_key_1",
            injections=(
                CredentialInjectionV1(placement=InjectionPlacement.HEADER, name="X-Gate-Secret", field="gate_secret"),
            ),
            created_by=SubjectRefV1(kind=SubjectKind.USER, id="user-1"),
            created_at_utc=NOW,
        )
    )

    assert (
        store.active_link(TEST_TEAM, "http:portainer", LinkOwnerKind.TEAM, TEST_TEAM, purpose=LinkPurpose.ACCOUNT)
        == team_account
    )
    assert (
        store.active_link(TEST_TEAM, "http:portainer", LinkOwnerKind.TEAM, TEST_TEAM, purpose=LinkPurpose.GATE)
        == team_gate
    )
    assert [item.link_id for item in store.list_links(TEST_TEAM, purpose=LinkPurpose.ACCOUNT)] == [team_account.link_id]
    assert [item.link_id for item in store.list_links(TEST_TEAM, purpose=LinkPurpose.GATE)] == [team_gate.link_id]
    assert len(store.list_links(TEST_TEAM, purpose=None)) == 2

    # Replacing the gate link revokes only the old gate link; the account link stays active.
    team_gate_2 = store.create_link(
        team_gate.model_copy(update={"link_id": "account_link_team_gate_2", "credential_key": "gate_key_2"})
    )
    assert store.get_link(team_gate.link_id).status is AccountLinkStatus.REVOKED
    assert store.get_link(team_account.link_id).status is AccountLinkStatus.ACTIVE
    assert (
        store.active_link(TEST_TEAM, "http:portainer", LinkOwnerKind.TEAM, TEST_TEAM, purpose=LinkPurpose.GATE)
        == team_gate_2
    )
    assert any(
        event.kind == "account_link_created" and event.detail.get("purpose") == "gate"
        for event in store.events(TEST_TEAM)
    )

    # The partial unique index still refuses a second active gate link for the same tool.
    with sqlite3.connect(str(store.settings.sqlite_path)) as conn:
        row = conn.execute(
            "SELECT * FROM access_account_links WHERE link_id = ?", (team_gate_2.link_id,)
        ).fetchone()
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                "INSERT INTO access_account_links VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                ("account_link_team_gate_dup", *row[1:]),
            )


@pytest.mark.asyncio
async def test_link_form_pins_shown_definition_and_refuses_when_tool_changes_before_submit(
    tmp_path: Path, monkeypatch, caplog
) -> None:
    """F4 (R3): changing a tool's hosts or injections between GET and POST refuses linking for both account and gate forms."""

    import os
    import re
    import time
    from types import SimpleNamespace

    from access_catalog.catalog import CatalogSource
    from secure_tool_broker.account_links import DEFINITION_DIGEST_FIELD, REASON_DEFINITION_CHANGED

    instance_root = tmp_path / "instance"
    tools_dir = instance_root / "control" / "access" / "tools"
    tools_dir.mkdir(parents=True)
    tool_file = tools_dir / "proposed-http-gitea.yaml"

    def write_def(yaml_text: str, *, bump_ns: int) -> None:
        tool_file.write_text(yaml_text, encoding="utf-8")
        stamp = time.time_ns() + bump_ns
        os.utime(tool_file, ns=(stamp, stamp))

    def_a = """
tools:
  - tool_id: http:gitea
    display_name: Gitea
    account: linked_credential
    hosts: [gitea.example.com]
    credential_injections:
      - {placement: header, name: Authorization, field: api_token, template: "token {value}"}
    gate_injections:
      - {placement: header, name: CF-Access-Client-Secret, field: client_secret}
"""
    def_b = """
tools:
  - tool_id: http:gitea
    display_name: Gitea
    account: linked_credential
    hosts: [gitea.example.com, mirror.example.net]
    credential_injections:
      - {placement: query, name: access_token, field: api_token}
    gate_injections:
      - {placement: query, name: cf_secret, field: client_secret}
"""
    def_a_reordered_description = """
tools:
  - tool_id: http:gitea
    display_name: Gitea
    description: Updated description only.
    account: linked_credential
    hosts: [gitea.example.com]
    credential_injections:
      - {placement: header, name: authorization, field: api_token, template: "token {value}"}
    gate_injections:
      - {placement: header, name: cf-access-client-secret, field: client_secret}
"""
    write_def(def_a, bump_ns=0)

    store = AccessRepository(
        resolve_storage_settings({"backend": "sqlite", "sqlite": {"path": str(tmp_path / "access.db")}})
    )
    gate = BrokerAccessGate(
        catalogs=CatalogSource(instance_root),
        verifier=broker_authority_verifier(),
        team_id=TEST_TEAM,
        access=None,
        links=store,
    )
    monkeypatch.setenv("GITEA_TOKEN", "personal-secret")
    save_credentials(CredentialOwnerScope.user("user-1"), gitea_personal=token_credential("GITEA_TOKEN"))
    stored_new: list[str] = []

    def fake_collect(payload, values, *, scope):
        stored_new.append(payload["credential_key"])
        return SimpleNamespace(status="success", content={}, error=None)

    monkeypatch.setattr("secure_tool_broker.account_links.collect_credential", fake_collect)
    service = SecureToolBrokerService(token=BROKER_ROOT, access_gate=gate)
    caplog.set_level(logging.WARNING)

    async with TestClient(TestServer(service.build_app())) as client:
        # 1. Account link form: GET shows definition A, file changes to B before POST -> refused.
        acct_created = await (
            await client.post(
                "/v1/account-link/sessions",
                headers=gateway_headers(),
                json={
                    "request_id": "req-pin-account",
                    "team_id": TEST_TEAM,
                    "tool_id": "http:gitea",
                    "owner_kind": "person",
                    "purpose": "account",
                    "person_id": "user-1",
                    "person_roles": ["member"],
                    "reason": "Link Gitea",
                },
            )
        ).json()
        acct_sid = acct_created["session_id"]
        acct_form = await (await client.get(f"/account-link/{acct_sid}")).text()
        assert "Authorization" in acct_form and "mirror.example.net" not in acct_form
        digest_match = re.search(rf'name="{DEFINITION_DIGEST_FIELD}" value="([0-9a-f]{{64}})"', acct_form)
        assert digest_match is not None

        # Open a gate session at definition A too, then replace the file with definition B.
        gate_created = await (
            await client.post(
                "/v1/account-link/sessions",
                headers=gateway_headers(),
                json={
                    "request_id": "req-pin-gate",
                    "team_id": TEST_TEAM,
                    "tool_id": "http:gitea",
                    "owner_kind": "team",
                    "purpose": "gate",
                    "person_id": "admin-1",
                    "person_roles": ["admin"],
                    "reason": "Link Gitea gate",
                },
            )
        ).json()
        gate_sid = gate_created["session_id"]
        gate_form = await (await client.get(f"/account-link/{gate_sid}")).text()
        assert "CF-Access-Client-Secret" in gate_form and "mirror.example.net" not in gate_form

        write_def(def_b, bump_ns=2_000_000_000)

        acct_submit = await client.post(
            f"/account-link/{acct_sid}",
            data={"credential_key": "gitea_personal", "confirm": "yes"},
        )
        assert acct_submit.status == 200
        acct_status = await (await client.get(f"/v1/account-link/sessions/{acct_sid}", headers=gateway_headers())).json()
        assert acct_status["status"] == "account_link_unavailable"
        assert acct_status["result"]["reason_code"] == REASON_DEFINITION_CHANGED
        assert "/link http:gitea" in acct_status["result"]["error"]

        # Submitting a new gate credential after the change refuses BEFORE storing the credential.
        gate_submit = await client.post(
            f"/account-link/{gate_sid}",
            data={"credential_source": "new", "field__client_secret": "gate-secret", "confirm": "yes"},
        )
        assert gate_submit.status == 200
        gate_status = await (await client.get(f"/v1/account-link/sessions/{gate_sid}", headers=gateway_headers())).json()
        assert gate_status["status"] == "account_link_unavailable"
        assert gate_status["result"]["reason_code"] == REASON_DEFINITION_CHANGED
        assert "/link http:gitea gate" in gate_status["result"]["error"]
        assert stored_new == [], "nothing is stored in the credential store when the definition changed"
        assert store.list_links(TEST_TEAM, purpose=None) == []

        # 2. Stale rendered tab: GET 1 shows B, file changes back to A, GET 2 refreshes session to A,
        #    submitting form with B's definition_digest is still refused.
        tab_created = await (
            await client.post(
                "/v1/account-link/sessions",
                headers=gateway_headers(),
                json={
                    "request_id": "req-pin-stale-tab",
                    "team_id": TEST_TEAM,
                    "tool_id": "http:gitea",
                    "owner_kind": "person",
                    "purpose": "account",
                    "person_id": "user-1",
                    "person_roles": ["member"],
                    "reason": "Stale tab check",
                },
            )
        ).json()
        tab_sid = tab_created["session_id"]
        tab_page_b = await (await client.get(f"/account-link/{tab_sid}")).text()
        digest_b = re.search(rf'name="{DEFINITION_DIGEST_FIELD}" value="([0-9a-f]{{64}})"', tab_page_b)
        assert digest_b is not None
        write_def(def_a, bump_ns=4_000_000_000)
        await client.get(f"/account-link/{tab_sid}")  # second tab refreshes session to A
        await client.post(
            f"/account-link/{tab_sid}",
            data={
                "credential_key": "gitea_personal",
                DEFINITION_DIGEST_FIELD: digest_b.group(1),
                "confirm": "yes",
            },
        )
        tab_status = await (await client.get(f"/v1/account-link/sessions/{tab_sid}", headers=gateway_headers())).json()
        assert tab_status["status"] == "account_link_unavailable"
        assert tab_status["result"]["reason_code"] == REASON_DEFINITION_CHANGED

        # 3. Unrelated change (description + header case only) still succeeds.
        ok_created = await (
            await client.post(
                "/v1/account-link/sessions",
                headers=gateway_headers(),
                json={
                    "request_id": "req-pin-unchanged",
                    "team_id": TEST_TEAM,
                    "tool_id": "http:gitea",
                    "owner_kind": "person",
                    "purpose": "account",
                    "person_id": "user-1",
                    "person_roles": ["member"],
                    "reason": "Unchanged hosts and injections",
                },
            )
        ).json()
        ok_sid = ok_created["session_id"]
        ok_page = await (await client.get(f"/account-link/{ok_sid}")).text()
        ok_digest = re.search(rf'name="{DEFINITION_DIGEST_FIELD}" value="([0-9a-f]{{64}})"', ok_page)
        assert ok_digest is not None
        write_def(def_a_reordered_description, bump_ns=6_000_000_000)
        await client.post(
            f"/account-link/{ok_sid}",
            data={
                "credential_key": "gitea_personal",
                DEFINITION_DIGEST_FIELD: ok_digest.group(1),
                "confirm": "yes",
            },
        )
        ok_status = await (await client.get(f"/v1/account-link/sessions/{ok_sid}", headers=gateway_headers())).json()
        assert ok_status["status"] == "account_link_created"

    assert "event=account_link_definition_changed" in caplog.text
