"""The broker's access gate against the real Cedar evaluator and SQLite store.

Covers: per-process caller tokens, signed task contexts (forged, expired,
unsigned, wrong person, wrong team), agent-type binding for agent processes,
unlisted web hosts in both modes, the agent-plus-person decision with grants,
and the real broker app running ``gog.exec`` with the exact argument list and
gog's own command filter.
"""

from __future__ import annotations

import contextlib
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from aiohttp.test_utils import TestClient, TestServer

from access_catalog.catalog import CatalogSource
from access_control.caller_tokens import (
    CALLER_GATEWAY,
    CALLER_MANAGER,
    BrokerCaller,
    agent_caller_label,
    derive_caller_token,
    verify_caller_token,
)
from access_control.cedar import CedarAccessClient
from access_control.decisions import AccessService
from access_control.entities import PersonPrincipal
from custom_messages.contracts.access_v2 import (
    AccessLevel,
    GrantV1,
    SubjectKind,
    SubjectRefV1,
    TargetKind,
    TargetRefV1,
)
from secure_tool_broker.access_gate import (
    REASON_ACCESS_DENIED,
    REASON_COMMAND_LINE_REJECTED,
    REASON_IDENTITY_REJECTED,
    REASON_UNLISTED_HOST,
    BrokerAccessGate,
)
from secure_tool_broker.service import SecureToolBrokerService
from storage.access_repository import AccessRepository
from storage.config import resolve_storage_settings
from tests.broker_access_support import (
    BROKER_ROOT,
    TEST_TEAM,
    agent_context,
    caller_headers,
    gateway_headers,
    open_gate,
)

ROOT = Path(__file__).resolve().parents[1]
BINARY = ROOT / "target" / "debug" / "ua-cedar-authorizer"
needs_cedar = pytest.mark.skipif(not BINARY.is_file(), reason="build ua-cedar-authorizer first (cargo build)")

MANAGER = BrokerCaller(CALLER_MANAGER)
OWNER = PersonPrincipal("user-1", TEST_TEAM, ("owner",))
MEMBER_ID = "user-2"


def gmail_search(gate: BrokerAccessGate, context: dict, caller: BrokerCaller = MANAGER):
    return gate.check_broker_action(caller, "google", "gog.exec", {"argv": ["gmail", "search", "x"]}, context)


# -- caller tokens -----------------------------------------------------------------


def test_caller_tokens_name_one_process_and_reject_tampering() -> None:
    token = derive_caller_token("root", agent_caller_label("ResearchAgent"))

    caller = verify_caller_token("root", token)
    assert caller is not None and caller.agent_type == "ResearchAgent" and caller.runs_agents
    assert verify_caller_token("other-root", token) is None
    assert verify_caller_token("root", token.replace("ResearchAgent", "TeamArchitect")) is None
    assert verify_caller_token("root", "root") is None, "the root secret is not a caller token"
    assert verify_caller_token("root", None) is None
    gateway = verify_caller_token("root", derive_caller_token("root", CALLER_GATEWAY))
    assert gateway is not None and gateway.is_gateway and not gateway.runs_agents
    with pytest.raises(ValueError):
        derive_caller_token("root", "agent/../../etc")


# -- identity (both modes) ---------------------------------------------------------


def test_open_gate_allows_a_verified_agent_request() -> None:
    result = gmail_search(open_gate(), agent_context())

    assert result.allowed and result.person_id == "user-1"
    assert result.resolution is not None and result.resolution.level is AccessLevel.READ


@pytest.mark.parametrize(
    ("change", "fragment"),
    [
        (lambda c: c.pop("task_context"), "no authority token"),
        (lambda c: c.update(canonical_user_id="user-9"), "different person"),
        (lambda c: c.update(team_id="team-other"), "another team"),
        (lambda c: c.pop("agent_id"), "does not name the agent"),
        (lambda c: c["task_context"].update(person="p-9999999999999999999999"), "signature"),
    ],
)
def test_gate_refuses_unverified_identity(change, fragment) -> None:
    context = agent_context()
    change(context)

    result = gmail_search(open_gate(), context)

    assert not result.allowed and result.reason_code == REASON_IDENTITY_REJECTED
    assert fragment in result.message


def test_gate_refuses_expired_and_foreign_key_contexts() -> None:
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

    from custom_transport.protocol1.authority_tokens import root_task_token
    from custom_transport.protocol1.host_keys import HostKeys
    from custom_transport.protocol1.identity import HostIdentity
    from tests.broker_access_support import broker_gateway_identity, broker_person_ref

    gw = broker_gateway_identity()
    now = datetime.now(timezone.utc)
    # Token issued inside cert validity window, but already expired 10 minutes ago.
    expired = root_task_token(
        gw,
        team=TEST_TEAM,
        root_task_id="task-exp",
        request_id="task_context_exp",
        person_ref=broker_person_ref("user-1"),
        issued=now - timedelta(minutes=30),
        expires_at=now - timedelta(minutes=10),
    )
    # Token signed by a foreign key not matching the gateway certificate.
    foreign_identity = HostIdentity(
        HostKeys(gw.runtime, gw.keys.key_id, Ed25519PrivateKey.generate(), b"0" * 32),
        gw.certificate,
    )
    foreign = root_task_token(
        foreign_identity,
        team=TEST_TEAM,
        root_task_id="task-for",
        request_id="task_context_for",
        person_ref=broker_person_ref("user-1"),
        issued=now,
    )
    for signed, fragment in ((expired, "not valid"), (foreign, "signature")):
        context = {**agent_context(), "task_context": signed}
        result = gmail_search(open_gate(), context)
        assert not result.allowed and fragment in result.message


def test_agent_process_can_only_act_as_its_own_type_and_services_cannot_use_tools() -> None:
    gate = open_gate()
    research = BrokerCaller(agent_caller_label("ResearchAgent"))

    assert gmail_search(gate, agent_context(named_agent_type="ResearchAgent"), research).allowed
    refused = gmail_search(gate, agent_context(named_agent_type="TeamArchitect"), research)
    assert not refused.allowed and "cannot act as TeamArchitect" in refused.message
    assert not gmail_search(gate, agent_context(), BrokerCaller(CALLER_GATEWAY)).allowed


def test_unlisted_hosts_are_refused_in_both_modes() -> None:
    result = open_gate().check_broker_action(
        MANAGER, "secure_requests", "get", {"url": "https://unknown.example.test/x"}, agent_context()
    )

    assert not result.allowed and result.reason_code == REASON_UNLISTED_HOST
    assert "web API tool" in result.next_step


# -- decisions with grants (authorization enabled) ---------------------------------


@pytest.fixture
def enabled_gate(tmp_path):
    from tests.broker_access_support import broker_authority_verifier

    store = AccessRepository(
        resolve_storage_settings({"backend": "sqlite", "sqlite": {"path": str(tmp_path / "access.db")}})
    )
    catalogs = CatalogSource(None)
    cedar = CedarAccessClient(binary=str(BINARY))
    service = AccessService(store=store, catalog=catalogs.current(), cedar=cedar, team_id=TEST_TEAM)
    gate = BrokerAccessGate(
        catalogs=catalogs,
        verifier=broker_authority_verifier(),
        team_id=TEST_TEAM,
        access=service,
    )
    yield gate, service
    cedar.close()


def grant(subject: SubjectRefV1, tool_id: str, level: AccessLevel) -> GrantV1:
    return GrantV1(
        grant_id="new",
        team_id=TEST_TEAM,
        subject=subject,
        target=TargetRefV1(kind=TargetKind.TOOL, id=tool_id),
        level=level,
        granted_by=SubjectRefV1(kind=SubjectKind.USER, id="user-1"),
        created_at_utc=datetime(2026, 1, 1, tzinfo=timezone.utc),
    )


AGENT_TYPE = SubjectRefV1(kind=SubjectKind.AGENT_TYPE, id=f"{TEST_TEAM}/GeneralAssistant")


@needs_cedar
def test_enabled_gate_needs_a_grant_for_the_agent_and_the_person(enabled_gate) -> None:
    gate, service = enabled_gate
    owner_context = agent_context(roles=("owner",))
    member_context = agent_context(MEMBER_ID, roles=("member",))

    denied = gmail_search(gate, owner_context)
    assert not denied.allowed and denied.reason_code == REASON_ACCESS_DENIED
    assert "read access" in denied.message and denied.next_step

    service.grant_by_person(OWNER, grant(AGENT_TYPE, "cli:google", AccessLevel.READ))
    assert gmail_search(gate, owner_context).allowed
    send = gate.check_broker_action(
        MANAGER, "google", "gog.exec", {"argv": ["gmail", "send", "--to", "a@b.c"]}, owner_context
    )
    assert not send.allowed, "a read grant does not cover sending"

    # Gmail uses each person's own login, so it counts as the member's own on
    # the person side; a team tool needs the member to hold access too.
    assert gmail_search(gate, member_context).allowed
    service.grant_by_person(OWNER, grant(AGENT_TYPE, "cli:bitwarden", AccessLevel.READ))

    def vault_search(context):
        return gate.check_broker_action(MANAGER, "bitwarden", "credential.search", {"query": "x"}, context)

    assert vault_search(owner_context).allowed
    member = vault_search(member_context)
    assert not member.allowed and "agents never exceed their person" in member.message


# -- the real broker app -----------------------------------------------------------


@pytest.mark.asyncio
async def test_broker_runs_gog_with_the_checked_command_only(monkeypatch, tmp_path) -> None:
    commands: list[list[str]] = []

    class Completed:
        returncode = 0
        stdout = "[]"
        stderr = ""

    def fake_run(command, **_kwargs):
        commands.append(list(command))
        return Completed()

    # The person's Google sign-in is covered in tests/test_google_per_person.py.
    monkeypatch.setattr(
        "secure_tool_broker.executors.signed_in_google", lambda *_args, **_kwargs: contextlib.nullcontext({})
    )
    # Per-person broker state in files, as in the other broker unit tests.
    monkeypatch.setenv("SECURE_TOOL_BROKER_CREDENTIAL_STATE_BACKEND_MODE", "files")
    monkeypatch.setenv("SECURE_TOOL_BROKER_CREDENTIALS_DIR", str(tmp_path / "broker_credentials"))
    monkeypatch.setattr("secure_tool_broker.executors.shutil.which", lambda _name: "/usr/local/bin/gog")
    monkeypatch.setattr("secure_tool_broker.executors.subprocess.run", fake_run)
    service = SecureToolBrokerService(token=BROKER_ROOT, access_gate=open_gate())
    body = {
        "provider": "google",
        "action": "gog.exec",
        "params": {"argv": ["gmail", "search", "newer_than:1d"]},
        "reason": "check mail",
        "context": agent_context(task_id="task-1"),
    }
    async with TestClient(TestServer(service.build_app())) as client:
        allowed = await client.post("/v1/tools/google", headers=caller_headers(), json=body)
        assert allowed.status == 200, await allowed.text()
        allowed_body = await allowed.json()
        assert allowed_body["status"] == "success", allowed_body
        root_token = await client.post(
            "/v1/tools/google", headers={"Authorization": f"Bearer {BROKER_ROOT}"}, json=body
        )
        gateway = await client.post("/v1/tools/google", headers=gateway_headers(), json=body)
        unsigned = await client.post(
            "/v1/tools/google",
            headers=caller_headers(),
            json={**body, "context": {k: v for k, v in body["context"].items() if k != "task_context"}},
        )
        unsigned_error = json.loads(await unsigned.text())

    assert root_token.status == 401
    assert gateway.status == 403
    assert unsigned.status == 403
    assert unsigned_error["reason_code"] == REASON_IDENTITY_REJECTED
    gog_runs = [command for command in commands if "gmail" in command]
    assert len(gog_runs) == 1
    assert "--enable-commands-exact=gmail.search" in gog_runs[0]
    assert "--readonly" in gog_runs[0], "a read command runs under gog's --readonly"


def test_only_read_commands_run_under_gog_readonly() -> None:
    from secure_tool_broker.cli_passthrough import check_command_line

    def open_decider(_target_id: str, *, is_file: bool, level: AccessLevel, consume: bool = True):
        return None

    def argv(*args: str) -> list[str]:
        return check_command_line(
            "gog",
            list(args),
            instance_root=None,
            person_id=None,
            decide_folder=open_decider,
        ).argv

    assert "--readonly" in argv("calendar", "events")
    assert "--readonly" not in argv("gmail", "send", "--to", "a@b.c", "--subject", "s")
    # Place search reads through a POST that gog's --readonly does not know.
    assert "--readonly" not in argv("maps", "places", "search", "cafe")


@pytest.mark.asyncio
async def test_gateway_routes_and_agent_routes_are_separate() -> None:
    service = SecureToolBrokerService(token=BROKER_ROOT, access_gate=open_gate())
    async with TestClient(TestServer(service.build_app())) as client:
        agent_on_auth = await client.get("/v1/auth/status", headers=caller_headers())
        gateway_on_mcp = await client.post(
            "/v1/mcp/connections/mcp_conn_x/invoke", headers=gateway_headers(), json={}
        )
        worker_on_hosting = await client.post(
            "/v1/mcp/hosted/h1/start", headers=caller_headers(agent_caller_label("ResearchAgent")), json={}
        )
        listing = await client.get("/v1/tools", headers=gateway_headers())

    assert agent_on_auth.status == 403
    assert gateway_on_mcp.status == 403
    assert worker_on_hosting.status == 403
    assert listing.status == 200


@needs_cedar
def test_the_trusted_profile_lets_team_lead_look_up_saved_credentials_but_not_use_them(enabled_gate) -> None:
    """Owner's decision 2026-09-27: "delete the lee bank credential" asked for two read approvals first."""

    from access_control.starter_profiles import apply_starter_profile

    gate, service = enabled_gate
    grants = apply_starter_profile(service, OWNER, "trusted", lead_agent_type="TeamArchitect")
    lead = agent_context(named_agent_type="TeamArchitect", roles=("owner",))

    def check(provider: str, action: str):
        return gate.check_broker_action(MANAGER, provider, action, {"item_name": "lee_bank_online_banking"}, lead)

    credential_grants = [grant for grant in grants if grant.target.id in {"cli:sealbox", "procedure:credentials"}]
    assert {(grant.target.id, grant.level, grant.delegation_depth) for grant in credential_grants} == {
        ("cli:sealbox", AccessLevel.READ, 0),
        ("procedure:credentials", AccessLevel.READ, 0),
    }, "read only, and TeamLead keeps it to itself"
    assert check("sealbox", "credential.search").allowed
    assert check("credential_catalog", "credential.get_metadata").allowed
    assert not check("sealbox", "credential.use_for_action").allowed, "using a credential still asks"

    member = PersonPrincipal(MEMBER_ID, TEST_TEAM, ("member",))
    member_grants = apply_starter_profile(service, member, "trusted", lead_agent_type="TeamArchitect")
    assert not {"cli:sealbox", "procedure:credentials"} & {grant.target.id for grant in member_grants}


class _Schedules:
    """Schedule rows for the gate's run checks (``task_identity.ScheduleFacts``)."""

    def __init__(self, *facts) -> None:
        self.rows = {fact.schedule_id: fact for fact in facts}

    def schedule_facts(self, schedule_id: str):
        return self.rows.get(schedule_id)


def _user_schedule(schedule_id: str, runner_type: str):
    from access_control.task_identity import ScheduleFacts

    return ScheduleFacts(schedule_id, True, "user-1", False, None, runner_type=runner_type)


@needs_cedar
def test_agents_in_a_scheduled_run_inherit_the_access_of_whom_they_work_for(tmp_path) -> None:
    """A worker running a person's job uses only the schedule's access; workers in
    the team lead's schedules and the runtime's timers get what the team lead
    hands on; the team lead keeps its own access for the person in every run."""

    from access_control.entities import schedule_subject
    from access_control.task_identity import ScheduleFacts, ScheduleRunLookup
    from custom_messages.contracts.access_v2 import DelegationMode
    from custom_transport.protocol1.authority_tokens import root_task_token
    from tests.broker_access_support import (
        broker_authority_verifier,
        broker_gateway_identity,
        broker_people_store,
        broker_scheduler_identity,
    )

    store = AccessRepository(resolve_storage_settings({"backend": "sqlite", "sqlite": {"path": str(tmp_path / "access.db")}}))
    catalogs = CatalogSource(None)
    cedar = CedarAccessClient(binary=str(BINARY))
    service = AccessService(store=store, catalog=catalogs.current(), cedar=cedar, team_id=TEST_TEAM)
    schedules = _Schedules(
        _user_schedule("digest", "GeneralAssistant"),
        _user_schedule("triage", "GeneralAssistant"),
        _user_schedule("morning", "TeamArchitect"),
        ScheduleFacts("heartbeat-launcher", True, "user-1", True, "heartbeat_launcher"),
    )
    people = broker_people_store()
    owner_rec = people.register(TEST_TEAM, "user-1", roles=("owner",))
    gate = BrokerAccessGate(
        catalogs=catalogs,
        verifier=broker_authority_verifier(people=people),
        team_id=TEST_TEAM,
        access=service,
        schedule_runs=ScheduleRunLookup(schedules, people),
    )
    scheduler = broker_scheduler_identity()

    def run_of(schedule_id: str, issuer=scheduler, agent_type: str = "GeneralAssistant") -> dict:
        token = root_task_token(
            issuer,
            team=TEST_TEAM,
            root_task_id=f"task-{schedule_id}",
            request_id=f"task_context_{schedule_id}",
            person_ref=owner_rec.person_ref,
            schedule_id=schedule_id if issuer is scheduler else None,
            issued=datetime.now(timezone.utc),
        )
        return {**agent_context(roles=("owner",), named_agent_type=agent_type), "task_context": token}

    try:
        # The digest job's access: every agent in its runs uses it, and only there.
        service.grant_by_person(
            OWNER,
            grant(schedule_subject(TEST_TEAM, "digest"), "cli:google", AccessLevel.READ).model_copy(
                update={"for_person_id": "user-1"}
            ),
        )
        assert gmail_search(gate, run_of("digest")).allowed
        assert not gmail_search(gate, run_of("triage")).allowed
        # Only the scheduler says a task is a schedule's run; a gateway token cannot carry a schedule_id.
        assert not gmail_search(gate, run_of("digest", broker_gateway_identity())).allowed
        assert not gmail_search(gate, agent_context(roles=("owner",))).allowed

        # The team lead's lasting access for the person, which it may hand on.
        lead = SubjectRefV1(kind=SubjectKind.AGENT_TYPE, id=f"{TEST_TEAM}/TeamArchitect")
        service.grant_by_person(
            OWNER,
            grant(lead, "cli:google", AccessLevel.READ).model_copy(
                update={"for_person_id": "user-1", "delegation_depth": 1, "delegation_mode": DelegationMode.AUTOMATIC}
            ),
        )
        assert gmail_search(gate, agent_context(roles=("owner",))).allowed, "a delegated task inherits it"
        assert gmail_search(gate, run_of("morning")).allowed, "the team lead's own schedule"
        assert gmail_search(gate, run_of("heartbeat-item-1")).allowed, "a heartbeat item has no schedule row"
        assert gmail_search(gate, run_of("heartbeat-launcher")).allowed, "a runtime timer"
        assert not gmail_search(gate, run_of("triage")).allowed, "a job's worker uses only the job's access"
        assert gmail_search(gate, run_of("triage", agent_type="TeamArchitect")).allowed, "the team lead keeps its own"
    finally:
        cedar.close()


def test_a_process_that_cannot_read_schedules_reads_a_run_as_a_job_run(caplog) -> None:
    from access_control.identity import ISSUER_SCHEDULER
    from access_control.task_identity import job_schedule_id
    from custom_messages.contracts.access_v2 import TaskContextV1

    now = datetime.now(timezone.utc)
    context = TaskContextV1(
        context_id="ctx-1",
        issuer=ISSUER_SCHEDULER,
        team_id=TEST_TEAM,
        person_id="user-1",
        schedule_id="digest",
        issued_at_utc=now,
        expires_at_utc=now + timedelta(hours=1),
    )

    with caplog.at_level("WARNING"):
        assert job_schedule_id(context, None, lead_agent_type="TeamArchitect") == "digest"
    assert "event=schedule_kind_unknown" in caplog.text


@needs_cedar
def test_the_broker_treats_built_in_maintenance_agents_as_system_agents(tmp_path) -> None:
    from access_control.entities import AGENT_ROLE_SYSTEM, AGENT_ROLE_WORKER
    from secure_tool_broker.access_gate import build_broker_access_gate
    from tests.broker_access_support import broker_trust_store

    gate = build_broker_access_gate(
        instance_root=None,
        team_id=TEST_TEAM,
        authorization_enabled=True,
        storage_settings=resolve_storage_settings({"backend": "sqlite", "sqlite": {"path": str(tmp_path / "access.db")}}),
        cedar_binary=str(BINARY),
        trust=broker_trust_store(),
    )
    try:
        assert gate.access is not None
        assert gate.access.agent_role_of("MemReviewAgent") == AGENT_ROLE_SYSTEM
        assert gate.access.agent_role_of("InternalImprovementAgent") == AGENT_ROLE_SYSTEM
        assert gate.access.agent_role_of("GeneralAssistant") == AGENT_ROLE_WORKER
    finally:
        gate.access.cedar.close()


# -- outdated links and team gate credentials -------------------------------------


GATED_TOOLS_YAML = """
tools:
  - tool_id: http:gitea
    display_name: Gitea
    account: linked_credential
    hosts: [gitea.example.com]
    credential_injections:
      - {placement: header, name: Authorization, field: api_token, template: "token {value}"}
      - {placement: query, name: tenant, field: tenant_id}
    gate_injections:
      - {placement: header, name: CF-Access-Client-Id, field: client_id}
      - {placement: header, name: CF-Access-Client-Secret, field: client_secret}
  - tool_id: http:public-gated
    display_name: Public Gated Docs
    account: none
    hosts: [docs.example.com]
    gate_injections:
      - {placement: header, name: X-Gate-Secret, field: gate_secret}
"""


@pytest.fixture
def gated_world(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from tests.broker_access_support import broker_authority_verifier

    monkeypatch.setenv("SECURE_TOOL_BROKER_CREDENTIAL_CATALOG_DB_PATH", str(tmp_path / "credential_catalog.db"))
    tools = tmp_path / "instance" / "control" / "access" / "tools"
    tools.mkdir(parents=True)
    (tools / "gated.yaml").write_text(GATED_TOOLS_YAML, encoding="utf-8")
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


def _make_link(
    store: AccessRepository,
    *,
    link_id: str,
    tool_id: str,
    owner_kind: str,
    owner_id: str,
    purpose: str = "account",
    injections: tuple,
):
    from custom_messages.contracts.access_v2 import AccountLinkV1, LinkOwnerKind, LinkPurpose
    from secure_tool_broker.credential_catalog import CatalogCredential
    from secure_tool_broker.credential_catalog_store import (
        CredentialCatalogStore,
        CredentialOwnerScope,
        resolve_catalog_db_path,
    )

    credential_key = f"key_{link_id}"
    scope = (
        CredentialOwnerScope.team(owner_id)
        if LinkOwnerKind(owner_kind) is LinkOwnerKind.TEAM
        else CredentialOwnerScope.user(owner_id)
    )
    CredentialCatalogStore(resolve_catalog_db_path()).put_credential(
        scope,
        credential_key,
        CatalogCredential(display_name=credential_key, purpose="test link").model_dump(
            mode="json", exclude_none=True
        ),
    )
    return store.create_link(
        AccountLinkV1(
            link_id=link_id,
            team_id=TEST_TEAM,
            tool_id=tool_id,
            owner_kind=LinkOwnerKind(owner_kind),
            owner_id=owner_id,
            purpose=LinkPurpose(purpose),
            credential_key=credential_key,
            injections=injections,
            created_by=SubjectRefV1(kind=SubjectKind.USER, id="user-1"),
            created_at_utc=datetime(2026, 11, 21, 12, 0, tzinfo=timezone.utc),
        )
    )


def test_gate_link_missing_and_outdated_are_refused_with_gate_command(gated_world) -> None:
    from access_control.tool_setup_states import FIXED_BY_ADMINISTRATOR, STEP_GATE_LINK, ToolSetupStates
    from custom_messages.contracts.access_v2 import CredentialInjectionV1, InjectionPlacement, ToolSetupState
    from secure_tool_broker.access_gate import REASON_ACCOUNT_LINK_OUTDATED, REASON_GATE_LINK_MISSING

    gate, store = gated_world

    def call_public():
        return gate.check_broker_action(
            MANAGER, "secure_requests", "get", {"url": "https://docs.example.com/index"}, agent_context()
        )

    missing = call_public()
    assert not missing.allowed and missing.reason_code == REASON_GATE_LINK_MISSING
    assert "/link http:public-gated gate" in missing.next_step
    state = ToolSetupStates(store).get(TEST_TEAM, "user-1", "http:public-gated")
    assert state is not None and (state.state, state.missing_step, state.fixed_by) == (
        ToolSetupState.NEEDS_SETUP,
        STEP_GATE_LINK,
        FIXED_BY_ADMINISTRATOR,
    )

    _make_link(
        store,
        link_id="gate_old",
        tool_id="http:public-gated",
        owner_kind="team",
        owner_id=TEST_TEAM,
        purpose="gate",
        injections=(CredentialInjectionV1(placement=InjectionPlacement.HEADER, name="X-Old-Gate", field="gate_secret"),),
    )
    outdated = call_public()
    assert not outdated.allowed and outdated.reason_code == REASON_ACCOUNT_LINK_OUTDATED
    assert "/link http:public-gated gate" in outdated.next_step

    valid = _make_link(
        store,
        link_id="gate_ok",
        tool_id="http:public-gated",
        owner_kind="team",
        owner_id=TEST_TEAM,
        purpose="gate",
        injections=(
            CredentialInjectionV1(
                placement=InjectionPlacement.HEADER, name="x-gate-secret", field="gate_secret", template="{value}"
            ),
        ),
    )
    allowed = call_public()
    assert allowed.allowed and allowed.account_link is None and allowed.gate_link == valid


def test_outdated_account_links_refuse_without_falling_back_and_gate_ignores_account_sharing(gated_world) -> None:
    from access_control.account_sharing import TeamAccountSharing
    from access_control.tool_setup_states import STEP_ACCOUNT_LINK, ToolSetupStates
    from custom_messages.contracts.access_v2 import AccountSharing, CredentialInjectionV1, InjectionPlacement, ToolSetupState
    from secure_tool_broker.access_gate import REASON_ACCOUNT_LINK_OUTDATED

    gate, store = gated_world
    tool = gate.catalog.tools["http:gitea"]
    gate_link = _make_link(
        store,
        link_id="gitea_gate",
        tool_id="http:gitea",
        owner_kind="team",
        owner_id=TEST_TEAM,
        purpose="gate",
        injections=(
            CredentialInjectionV1(placement=InjectionPlacement.HEADER, name="cf-access-client-secret", field="client_secret"),
            CredentialInjectionV1(placement=InjectionPlacement.HEADER, name="cf-access-client-id", field="client_id"),
        ),
    )
    matching_account = (
        CredentialInjectionV1(placement=InjectionPlacement.QUERY, name="tenant", field="tenant_id", template="{value}"),
        CredentialInjectionV1(
            placement=InjectionPlacement.HEADER, name="authorization", field="api_token", template="token {value}"
        ),
    )
    outdated_account = (
        CredentialInjectionV1(placement=InjectionPlacement.HEADER, name="X-Old-Token", field="api_token"),
    )

    def call_gitea(person_id: str = "user-1"):
        return gate.check_broker_action(
            MANAGER,
            "secure_requests",
            "get",
            {"url": "https://gitea.example.com/api/v1/repos"},
            agent_context(person_id),
        )

    # Team account link is outdated -> refused with team /link command.
    _make_link(
        store,
        link_id="gitea_team_old",
        tool_id="http:gitea",
        owner_kind="team",
        owner_id=TEST_TEAM,
        injections=outdated_account,
    )
    team_refused = call_gitea()
    assert not team_refused.allowed and team_refused.reason_code == REASON_ACCOUNT_LINK_OUTDATED
    assert "/link http:gitea team" in team_refused.next_step
    assert ToolSetupStates(store).get(TEST_TEAM, "user-1", "http:gitea").missing_step == STEP_ACCOUNT_LINK

    # Valid team link works, even with reordered / lowercase-header / explicit-default injections.
    team_valid = _make_link(
        store,
        link_id="gitea_team_ok",
        tool_id="http:gitea",
        owner_kind="team",
        owner_id=TEST_TEAM,
        injections=matching_account,
    )
    team_ok = call_gitea()
    assert team_ok.allowed and team_ok.account_link == team_valid and team_ok.gate_link == gate_link

    # Outdated personal link is refused with person /link command and never falls back to the valid team link.
    _make_link(
        store,
        link_id="gitea_person_old",
        tool_id="http:gitea",
        owner_kind="person",
        owner_id="user-1",
        injections=outdated_account,
    )
    person_refused = call_gitea()
    assert not person_refused.allowed and person_refused.reason_code == REASON_ACCOUNT_LINK_OUTDATED
    assert "/link http:gitea." in person_refused.next_step and "/link http:gitea team" not in person_refused.next_step
    assert ToolSetupStates(store).get(TEST_TEAM, "user-1", "http:gitea").state is ToolSetupState.NEEDS_SETUP

    # Making the service private still uses the team gate link alongside the person's matching account link.
    TeamAccountSharing(store, TEST_TEAM).choose_tool(tool, AccountSharing.PRIVATE, by="user-1")
    person_valid = _make_link(
        store,
        link_id="gitea_person_ok",
        tool_id="http:gitea",
        owner_kind="person",
        owner_id="user-1",
        injections=matching_account,
    )
    private_ok = call_gitea()
    assert private_ok.allowed and private_ok.account_link == person_valid and private_ok.gate_link == gate_link


def test_sign_in_tool_skips_outdated_team_fallback_link_instead_of_blocking_sign_in(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog
) -> None:
    import logging
    from access_catalog.catalog import CatalogSource, ToolCatalog
    from access_control.account_sharing import TeamAccountSharing
    from custom_messages.contracts.access_v2 import AccountSharing, CredentialInjectionV1, InjectionPlacement
    from secure_tool_broker.access_gate import BrokerAccessGate
    from tests.broker_access_support import broker_authority_verifier

    monkeypatch.setenv("SECURE_TOOL_BROKER_CREDENTIAL_CATALOG_DB_PATH", str(tmp_path / "credential_catalog.db"))

    store = AccessRepository(
        resolve_storage_settings({"backend": "sqlite", "sqlite": {"path": str(tmp_path / "access.db")}})
    )
    base_catalog = CatalogSource(None).current()
    base_x = base_catalog.tools["cli:x"]
    updated_x = base_x.model_copy(
        update={
            "credential_injections": (
                CredentialInjectionV1(placement=InjectionPlacement.ENV, name="X_API_TOKEN", field="api_token"),
            )
        }
    )
    TeamAccountSharing(store, TEST_TEAM).choose_tool(updated_x, AccountSharing.SHARED, by="user-1")
    custom_catalog = ToolCatalog(
        tools={**base_catalog.tools, "cli:x": updated_x},
        tool_sets=base_catalog.tool_sets,
        http_hosts=base_catalog.http_hosts,
    )

    class _StaticCatalogs:
        def current(self) -> ToolCatalog:
            return custom_catalog

    gate = BrokerAccessGate(
        catalogs=_StaticCatalogs(),  # type: ignore[arg-type]
        verifier=broker_authority_verifier(),
        team_id=TEST_TEAM,
        access=None,
        links=store,
    )
    resolution = custom_catalog.resolve_broker_action("x", "me", {})

    # Outdated team fallback link: gate allows with account_link=None and logs event=broker_team_link_outdated
    # so people who have their own sign-in keep working and others receive sign-in guidance from the executor.
    _make_link(
        store,
        link_id="x_team_old",
        tool_id="cli:x",
        owner_kind="team",
        owner_id=TEST_TEAM,
        injections=(CredentialInjectionV1(placement=InjectionPlacement.ENV, name="OLD_X_TOKEN", field="api_token"),),
    )
    with caplog.at_level(logging.WARNING, logger="secure_tool_broker.access_gate"):
        skipped = gate.check(MANAGER, resolution, agent_context("user-1"))
    assert skipped.allowed and skipped.account_link is None
    assert "event=broker_team_link_outdated" in caplog.text
    assert "link_id=x_team_old" in caplog.text
    assert "/link cli:x team" in caplog.text

    # Matching team fallback link: passed through for callers without a personal sign-in.
    matching = _make_link(
        store,
        link_id="x_team_ok",
        tool_id="cli:x",
        owner_kind="team",
        owner_id=TEST_TEAM,
        injections=updated_x.credential_injections,
    )
    allowed = gate.check(MANAGER, resolution, agent_context("user-1"))
    assert allowed.allowed and allowed.account_link == matching


@needs_cedar
def test_gh_api_access_gate_enforces_read_full_and_refuses_unparsed_commands(enabled_gate) -> None:
    gate, service = enabled_gate
    owner_context = agent_context(roles=("owner",))

    service.grant_by_person(OWNER, grant(AGENT_TYPE, "cli:github", AccessLevel.READ))

    def check(target_gate: BrokerAccessGate, argv: list[str]):
        return target_gate.check_broker_action(MANAGER, "github", "gh.exec", {"argv": argv}, owner_context)

    for read_argv in (
        ["api", "repos/o/r"],
        ["api", "repos/o/r", "--jq", ".name"],
        ["api", "repos/o/r", "-H", "Accept: application/vnd.github+json"],
        ["api", "repos/o/r", "--paginate"],
        ["api", "-X", "GET", "search/issues", "-f", "q=repo:o/r is:open"],
    ):
        allowed = check(gate, read_argv)
        assert allowed.allowed, (read_argv, allowed.message)
        assert allowed.resolution is not None and allowed.resolution.level is AccessLevel.READ

    for full_only_argv in (
        ["api", "repos/o/r/issues", "--template", "--method=GET", "-f", "title=x"],
        ["api", "repos/o/r/issues", "--jq", "--method=GET", "-f", "title=x"],
        ["api", "repos/o/r", "-X", "GET", "--input", "-"],
        ["api", "repos/o/r", "-X", "HEAD", "-f", "a=b"],
        ["api", "graphql", "-X", "GET"],
        ["api", "//graphql?query=x", "-X", "GET"],
        ["api", "graphql", "-f", "query=mutation{x}"],
    ):
        denied = check(gate, full_only_argv)
        assert not denied.allowed, full_only_argv
        assert denied.reason_code == REASON_ACCESS_DENIED, full_only_argv
        assert denied.resolution is not None and denied.resolution.level is AccessLevel.FULL

    rejected_argvs = (
        ["api", "repos/o/r", "-X", "GET", "-X", "DELETE"],
        ["api", "repos/o/r", "--method=GET", "--method=DELETE"],
        ["api", "graphql", "-X", "GET", "-X", "POST", "-f", "query=mutation{x}"],
        ["api", "repos/o/r", "--method=", "-f", "title=x"],
        ["api", "repos/o/r", "--unknown-flag"],
    )
    for rejected_argv in rejected_argvs:
        refused = check(gate, rejected_argv)
        assert not refused.allowed, rejected_argv
        assert refused.reason_code == REASON_COMMAND_LINE_REJECTED, rejected_argv
        assert refused.message and refused.next_step == ""

    # Even a full holder and an open gate (authorization off) refuse unparsed command lines.
    service.grant_by_person(OWNER, grant(AGENT_TYPE, "cli:github", AccessLevel.FULL))
    unrestricted = open_gate()
    for target_gate in (gate, unrestricted):
        for rejected_argv in rejected_argvs:
            refused = check(target_gate, rejected_argv)
            assert not refused.allowed, rejected_argv
            assert refused.reason_code == REASON_COMMAND_LINE_REJECTED, rejected_argv
            assert refused.message and refused.next_step == ""


@needs_cedar
@pytest.mark.asyncio
async def test_broker_http_refuses_unparsed_gh_api_without_running_subprocess(
    monkeypatch, enabled_gate
) -> None:
    gate, service_access = enabled_gate
    service_access.grant_by_person(OWNER, grant(AGENT_TYPE, "cli:github", AccessLevel.FULL))

    def fake_run(_command, **_kwargs):
        raise AssertionError("refused gh api command must not invoke subprocess")

    monkeypatch.setattr("secure_tool_broker.executors.shutil.which", lambda _name: "/usr/local/bin/gh")
    monkeypatch.setattr("secure_tool_broker.executors.subprocess.run", fake_run)

    refused_lines = (
        (["api", "repos/o/r", "-X", "GET", "-X", "DELETE"], "only be specified once"),
        # An endpoint address urlsplit cannot read is refused, not answered with HTTP 500.
        (["api", "http://[x]/repos/o/r"], "not a valid address"),
    )
    for target_gate in (gate, open_gate()):
        broker = SecureToolBrokerService(token=BROKER_ROOT, access_gate=target_gate)
        for argv, reason in refused_lines:
            body = {
                "provider": "github",
                "action": "gh.exec",
                "params": {"argv": argv},
                "reason": "probe a refused gh api line",
                "context": agent_context(roles=("owner",), task_id="task-1"),
            }
            async with TestClient(TestServer(broker.build_app())) as client:
                response = await client.post("/v1/tools/github", headers=caller_headers(), json=body)
                payload = json.loads(await response.text())
            assert response.status == 403, argv
            assert payload["reason_code"] == REASON_COMMAND_LINE_REJECTED, argv
            assert reason in payload["error"], argv
            assert "next_step" not in payload, argv


def test_gate_refuses_unparsable_gog_lines_before_the_access_decision(enabled_gate) -> None:
    gate, _service = enabled_gate
    context = agent_context(roles=("owner",))
    argv = ["gmail", "-abc"]  # a combined short flag the command-table parser refuses

    for target_gate in (gate, open_gate()):
        refused = target_gate.check_broker_action(MANAGER, "google", "gog.exec", {"argv": argv}, context)
        assert not refused.allowed
        assert refused.reason_code == REASON_COMMAND_LINE_REJECTED
        assert "combined short flags" in refused.message and refused.next_step == ""


def test_installed_cli_command_named_unparsed_is_not_mistaken_for_a_parse_failure(tmp_path) -> None:
    from access_catalog.catalog import UNPARSED_COMMAND_OPERATION
    from access_catalog.instance_tools import write_instance_tool
    from custom_messages.contracts.access_v2 import ClassificationSource, ProposedCliToolV1
    from custom_messages.contracts.cli_tool_v1 import InstalledCliV1

    write_instance_tool(
        tmp_path,
        ProposedCliToolV1(
            tool_id="cli:demo",
            display_name="Demo CLI",
            installed_cli=InstalledCliV1(
                binary_path="team/tools/demo/demo", sha256="a" * 64, commands={"unparsed": "read"}
            ),
        ),
    )
    gate = open_gate(instance_root=tmp_path)
    context = agent_context(roles=("owner",))

    listed = gate.check_broker_action(MANAGER, "demo", "exec", {"argv": ["unparsed"]}, context)
    assert listed.resolution is not None
    assert listed.resolution.operation == UNPARSED_COMMAND_OPERATION
    assert not listed.resolution.command_line_rejected
    assert listed.resolution.source is ClassificationSource.TRUSTED
    assert listed.resolution.level is AccessLevel.READ
    assert listed.allowed, (listed.reason_code, listed.message)

    # A line the parser refuses on the same CLI is flagged and refused.
    broken = gate.check_broker_action(MANAGER, "demo", "exec", {"argv": ["unparsed", "--"]}, context)
    assert broken.resolution is not None and broken.resolution.operation == UNPARSED_COMMAND_OPERATION
    assert broken.resolution.command_line_rejected
    assert not broken.allowed and broken.reason_code == REASON_COMMAND_LINE_REJECTED


def test_bare_unparsed_command_group_is_decided_not_refused_as_a_parse_failure(tmp_path) -> None:
    from access_catalog.catalog import UNPARSED_COMMAND_OPERATION
    from access_catalog.instance_tools import write_instance_tool
    from custom_messages.contracts.access_v2 import ClassificationSource, ProposedCliToolV1
    from custom_messages.contracts.cli_tool_v1 import InstalledCliV1

    write_instance_tool(
        tmp_path,
        ProposedCliToolV1(
            tool_id="cli:demo",
            display_name="Demo CLI",
            installed_cli=InstalledCliV1(
                binary_path="team/tools/demo/demo", sha256="a" * 64, commands={"unparsed.list": "read"}
            ),
        ),
    )
    gate = open_gate(instance_root=tmp_path)
    context = agent_context(roles=("owner",))

    # "unparsed" is only a group here: the bare word parses, is not listed and
    # needs full, but it is not a parse failure, so the gate does not refuse it.
    group = gate.check_broker_action(MANAGER, "demo", "exec", {"argv": ["unparsed"]}, context)
    assert group.resolution is not None
    assert group.resolution.operation == UNPARSED_COMMAND_OPERATION
    assert not group.resolution.command_line_rejected
    assert group.resolution.source is ClassificationSource.UNREVIEWED
    assert group.resolution.level is AccessLevel.FULL
    assert group.reason_code != REASON_COMMAND_LINE_REJECTED
    assert group.allowed, (group.reason_code, group.message)


# -- F2: broker-backed fn:execution_control SSH one-time grant single-spend -------


def _make_ssh_hook_and_gate(tmp_path: Path, *, person: PersonPrincipal = OWNER):
    """Build a real Cedar hook agent + BrokerAccessGate sharing one SQLite store."""
    from types import SimpleNamespace

    from access_catalog.catalog import load_catalog
    from custom_agents import access_runtime
    from runtime_settings.instance_layout import InstanceLayout
    from tests.broker_access_support import (
        forget_task_context_keys,
        signed_task_token,
        use_broker_authority_verifier,
    )

    forget_task_context_keys()
    verifier = use_broker_authority_verifier()
    access_runtime._runtime_access.cache_clear()
    layout = InstanceLayout(root=tmp_path / "instance")
    layout.workspaces_dir.mkdir(parents=True, exist_ok=True)
    (layout.workspaces_dir / "team").mkdir(parents=True, exist_ok=True)
    (layout.workspaces_dir / "agents").mkdir(parents=True, exist_ok=True)
    (layout.workspaces_dir / "users" / person.person_id).mkdir(parents=True, exist_ok=True)
    storage = resolve_storage_settings({"backend": "sqlite", "sqlite": {"path": str(tmp_path / "manager.db")}})
    signed = signed_task_token(person.person_id, team_id=TEST_TEAM, roles=person.roles, root_task_id="task-ssh-1")
    meta = SimpleNamespace(gateway_context=SimpleNamespace(task_context=signed), conversation_id="conv-ssh-1")
    task_manager = SimpleNamespace(
        storage_settings=storage,
        current_task_id="task-ssh-1",
        get_task_info=lambda _tid: SimpleNamespace(meta=meta),
        add_task_terminal_callback=lambda _cb: None,
        add_task_release_callback=lambda _cb: None,
    )
    worker_type = "WebResearchAgent"
    worker_id = f"agent-{worker_type}-1"
    ua_agent = SimpleNamespace(
        id=worker_id,
        named_agent_type=worker_type,
        team_id=TEST_TEAM,
        is_team_lead=False,
        access_role="worker",
        authorization_config={"enabled": True, "cedar_binary_path": str(BINARY)},
        task_manager=task_manager,
        instance_root=layout.root,
        workspace_dir=str(layout.workspaces_dir),
        work_id=signed.bound_to.request_id,
    )
    repo = AccessRepository(storage)
    cedar = CedarAccessClient(binary=str(BINARY))
    broker_service = AccessService(store=repo, catalog=load_catalog(None), cedar=cedar, team_id=TEST_TEAM)
    gate = BrokerAccessGate(
        catalogs=CatalogSource(None),
        verifier=verifier,
        team_id=TEST_TEAM,
        access=broker_service,
        links=repo,
    )
    return storage, layout, repo, broker_service, gate, ua_agent, signed, cedar


def _grant_one_time(
    service: AccessService,
    *,
    agent_type: str,
    work_id: str,
    target: TargetRefV1,
    level: AccessLevel,
    uses: int = 1,
) -> GrantV1:
    from custom_messages.contracts.access_v2 import GrantLifetime

    return service.grant_by_person(
        OWNER,
        GrantV1(
            grant_id="new",
            team_id=TEST_TEAM,
            subject=SubjectRefV1(kind=SubjectKind.AGENT_TYPE, id=f"{TEST_TEAM}/{agent_type}"),
            target=target,
            level=level,
            lifetime=GrantLifetime.ONE_TIME,
            task_id=work_id,
            uses_remaining=uses,
            for_person_id=OWNER.person_id,
            granted_by=SubjectRefV1(kind=SubjectKind.USER, id=OWNER.person_id),
            created_at_utc=datetime.now(timezone.utc),
        ),
    )


@needs_cedar
def test_f2_ssh_one_time_grant_hook_and_broker_spend_once(tmp_path: Path) -> None:
    """FA-01 / F2: Broker-backed fn:execution_control SSH tools spend a one-time grant once across hook + broker."""
    from access_control.data_folders import DataFolderRegistry
    from custom_agents.access_runtime import decide_call
    from custom_tools.runtime_context import set_agent_ref, task_work
    from tests.broker_access_support import forget_task_context_keys

    _storage, _layout, repo, service, gate, ua_agent, signed, cedar = _make_ssh_hook_and_gate(tmp_path)
    try:
        base_ctx = {
            "agent_id": ua_agent.id,
            "named_agent_type": ua_agent.named_agent_type,
            "team_id": TEST_TEAM,
            "task_id": "task-ssh-1",
            "canonical_user_id": OWNER.person_id,
            "task_context": signed.model_dump(mode="json"),
        }

        # Case 1A: 1-use grant across open, read, and run spends once and succeeds.
        for idx, (action, params) in enumerate(
            (
                ("open_execution_ssh_session", {"session_id": "sess-1"}),
                ("read_execution_ssh_session", {"session_id": "sess-1"}),
                ("run_execution_ssh_command", {"session_id": "sess-1", "command": "echo ok"}),
            ),
            start=1,
        ):
            grant = _grant_one_time(
                service,
                agent_type=ua_agent.named_agent_type,
                work_id=ua_agent.work_id,
                target=TargetRefV1(kind=TargetKind.TOOL, id="fn:execution_control"),
                level=AccessLevel.WRITE,
                uses=1,
            )
            op_id = f"tool_call:ssh-1a-{idx}"
            with task_work("task-ssh-1"):
                set_agent_ref(ua_agent)
                try:
                    hook_dec = decide_call(ua_agent, action, params, operation_id=op_id)
                    assert hook_dec is not None and hook_dec.allowed
                    assert repo.get(grant.grant_id).uses_remaining == 0
                    gate_res = gate.check_broker_action(
                        MANAGER, "execution_ssh", action, params, {**base_ctx, "call_operation_id": op_id}
                    )
                finally:
                    set_agent_ref(None)
            assert gate_res.allowed, (action, gate_res.reason_code, gate_res.message)
            assert repo.get(grant.grant_id).uses_remaining == 0
            consumed = [e for e in repo.events(TEST_TEAM, grant_id=grant.grant_id) if e.kind == "grant_consumed"]
            assert len(consumed) == 1

        # Case 1B: 2-use grant loses exactly one use per tool call across two calls.
        g2 = _grant_one_time(
            service,
            agent_type=ua_agent.named_agent_type,
            work_id=ua_agent.work_id,
            target=TargetRefV1(kind=TargetKind.TOOL, id="fn:execution_control"),
            level=AccessLevel.WRITE,
            uses=2,
        )
        for call_num, expected_left in ((1, 1), (2, 0)):
            op_id = f"tool_call:ssh-1b-{call_num}"
            with task_work("task-ssh-1"):
                set_agent_ref(ua_agent)
                try:
                    hook_dec = decide_call(
                        ua_agent, "open_execution_ssh_session", {"session_id": "sess-1"}, operation_id=op_id
                    )
                    assert hook_dec is not None and hook_dec.allowed
                    gate_res = gate.check_broker_action(
                        MANAGER,
                        "execution_ssh",
                        "open_execution_ssh_session",
                        {"session_id": "sess-1"},
                        {**base_ctx, "call_operation_id": op_id},
                    )
                finally:
                    set_agent_ref(None)
            assert gate_res.allowed, (call_num, gate_res.reason_code, gate_res.message)
            assert repo.get(g2.grant_id).uses_remaining == expected_left
            consumed = [e for e in repo.events(TEST_TEAM, grant_id=g2.grant_id) if e.kind == "grant_consumed"]
            assert len(consumed) == call_num

        # Case 1C: upload_execution_ssh_bundle with 1-use fn:execution_control + 1-use data/bundle.
        bundle_dir = tmp_path / "data_bundle"
        bundle_dir.mkdir()
        (bundle_dir / "deploy.sh").write_text("echo ok\n", encoding="utf-8")
        DataFolderRegistry(repo, TEST_TEAM).register(
            OWNER,
            name="bundle",
            path=str(bundle_dir),
            writable=False,
            reason="test",
            protected=(),
            now=datetime.now(timezone.utc),
        )
        g_exec = _grant_one_time(
            service,
            agent_type=ua_agent.named_agent_type,
            work_id=ua_agent.work_id,
            target=TargetRefV1(kind=TargetKind.TOOL, id="fn:execution_control"),
            level=AccessLevel.WRITE,
            uses=1,
        )
        g_folder = _grant_one_time(
            service,
            agent_type=ua_agent.named_agent_type,
            work_id=ua_agent.work_id,
            target=TargetRefV1(kind=TargetKind.FOLDER, id="data/bundle"),
            level=AccessLevel.READ,
            uses=1,
        )
        op_upload = "tool_call:ssh-1c-upload"
        with task_work("task-ssh-1"):
            set_agent_ref(ua_agent)
            try:
                hook_dec = decide_call(
                    ua_agent,
                    "upload_execution_ssh_bundle",
                    {
                        "session_id": "sess-1",
                        "paths_json": json.dumps([str(bundle_dir / "deploy.sh")]),
                        "remote_destination": "~/deploy",
                    },
                    operation_id=op_upload,
                )
                assert hook_dec is not None and hook_dec.allowed
                gate_res = gate.check_broker_action(
                    MANAGER,
                    "execution_ssh",
                    "upload_execution_ssh_bundle",
                    {"session_id": "sess-1", "entries": [], "remote_destination": "~/deploy"},
                    {**base_ctx, "call_operation_id": op_upload},
                )
            finally:
                set_agent_ref(None)
        assert gate_res.allowed, (gate_res.reason_code, gate_res.message)
        assert repo.get(g_exec.grant_id).uses_remaining == 0
        assert repo.get(g_folder.grant_id).uses_remaining == 0
        assert len([e for e in repo.events(TEST_TEAM, grant_id=g_exec.grant_id) if e.kind == "grant_consumed"]) == 1
        assert len([e for e in repo.events(TEST_TEAM, grant_id=g_folder.grant_id) if e.kind == "grant_consumed"]) == 1

        # Case 1D: plan_execution_ssh_target stages by calling broker probe_execution_ssh_host_key.
        g_plan = _grant_one_time(
            service,
            agent_type=ua_agent.named_agent_type,
            work_id=ua_agent.work_id,
            target=TargetRefV1(kind=TargetKind.TOOL, id="fn:execution_control"),
            level=AccessLevel.WRITE,
            uses=1,
        )
        op_plan = "tool_call:ssh-1d-plan"
        with task_work("task-ssh-1"):
            set_agent_ref(ua_agent)
            try:
                hook_dec = decide_call(
                    ua_agent,
                    "plan_execution_ssh_target",
                    {"host": "198.51.100.10", "username": "ops", "platform": "linux"},
                    operation_id=op_plan,
                )
                assert hook_dec is not None and hook_dec.allowed
                gate_res = gate.check_broker_action(
                    MANAGER,
                    "execution_ssh",
                    "probe_execution_ssh_host_key",
                    {"host": "198.51.100.10", "port": 22},
                    {**base_ctx, "call_operation_id": op_plan},
                )
            finally:
                set_agent_ref(None)
        assert gate_res.allowed, (gate_res.reason_code, gate_res.message)
        assert repo.get(g_plan.grant_id).uses_remaining == 0
    finally:
        cedar.close()
        forget_task_context_keys()


@needs_cedar
def test_f2_broker_ssh_decides_fresh_and_rejects_forged_replayed_or_mismatched_operation_ids(tmp_path: Path) -> None:
    """F2 security invariants: blocks, revocations, levels, replays, forgeries, and cross-call/agent/task reuse."""
    from custom_agents.access_runtime import decide_call
    from custom_messages.contracts.access_v2 import GrantKind, GrantLifetime
    from custom_tools.runtime_context import set_agent_ref, task_work
    from tests.broker_access_support import forget_task_context_keys, signed_task_token

    _storage, _layout, repo, service, gate, ua_agent, signed, cedar = _make_ssh_hook_and_gate(tmp_path)
    try:
        base_ctx = {
            "agent_id": ua_agent.id,
            "named_agent_type": ua_agent.named_agent_type,
            "team_id": TEST_TEAM,
            "task_id": "task-ssh-1",
            "canonical_user_id": OWNER.person_id,
            "task_context": signed.model_dump(mode="json"),
        }

        # 1. Replaying the same call_operation_id after the broker already claimed it:
        #    - on an exhausted 1-use grant -> refused;
        #    - on a 2-use grant (1 left) -> spends the second use normally (does not reuse held use).
        g_replay_1 = _grant_one_time(
            service,
            agent_type=ua_agent.named_agent_type,
            work_id=ua_agent.work_id,
            target=TargetRefV1(kind=TargetKind.TOOL, id="fn:execution_control"),
            level=AccessLevel.WRITE,
            uses=1,
        )
        op_replay_1 = "tool_call:ssh-replay-1"
        with task_work("task-ssh-1"):
            set_agent_ref(ua_agent)
            try:
                assert decide_call(ua_agent, "open_execution_ssh_session", {"session_id": "s1"}, operation_id=op_replay_1).allowed
            finally:
                set_agent_ref(None)
        first_claim = gate.check_broker_action(
            MANAGER, "execution_ssh", "open_execution_ssh_session", {"session_id": "s1"}, {**base_ctx, "call_operation_id": op_replay_1}
        )
        second_claim = gate.check_broker_action(
            MANAGER, "execution_ssh", "open_execution_ssh_session", {"session_id": "s1"}, {**base_ctx, "call_operation_id": op_replay_1}
        )
        assert first_claim.allowed
        assert not second_claim.allowed and second_claim.reason_code == REASON_ACCESS_DENIED
        assert repo.get(g_replay_1.grant_id).uses_remaining == 0

        g_replay_2 = _grant_one_time(
            service,
            agent_type=ua_agent.named_agent_type,
            work_id=ua_agent.work_id,
            target=TargetRefV1(kind=TargetKind.TOOL, id="fn:execution_control"),
            level=AccessLevel.WRITE,
            uses=2,
        )
        op_replay_2 = "tool_call:ssh-replay-2"
        with task_work("task-ssh-1"):
            set_agent_ref(ua_agent)
            try:
                assert decide_call(ua_agent, "open_execution_ssh_session", {"session_id": "s1"}, operation_id=op_replay_2).allowed
            finally:
                set_agent_ref(None)
        assert gate.check_broker_action(
            MANAGER, "execution_ssh", "open_execution_ssh_session", {"session_id": "s1"}, {**base_ctx, "call_operation_id": op_replay_2}
        ).allowed
        assert repo.get(g_replay_2.grant_id).uses_remaining == 1
        # Second broker request reusing op_replay_2 cannot reuse the claimed use; it spends the 2nd use normally.
        assert gate.check_broker_action(
            MANAGER, "execution_ssh", "open_execution_ssh_session", {"session_id": "s1"}, {**base_ctx, "call_operation_id": op_replay_2}
        ).allowed
        assert repo.get(g_replay_2.grant_id).uses_remaining == 0
        # Third request is now refused (the fallback spend did not create a reusable held use).
        assert not gate.check_broker_action(
            MANAGER, "execution_ssh", "open_execution_ssh_session", {"session_id": "s1"}, {**base_ctx, "call_operation_id": op_replay_2}
        ).allowed

        # 2. Forged call_operation_id (hook never ran):
        #    spends the 1-use grant normally on request 1 without creating a reusable use -> request 2 refused.
        g_forged = _grant_one_time(
            service,
            agent_type=ua_agent.named_agent_type,
            work_id=ua_agent.work_id,
            target=TargetRefV1(kind=TargetKind.TOOL, id="fn:execution_control"),
            level=AccessLevel.WRITE,
            uses=1,
        )
        forged_ctx = {**base_ctx, "call_operation_id": "tool_call:forged-never-in-hook"}
        assert gate.check_broker_action(
            MANAGER, "execution_ssh", "open_execution_ssh_session", {"session_id": "s1"}, forged_ctx
        ).allowed
        assert repo.get(g_forged.grant_id).uses_remaining == 0
        assert not gate.check_broker_action(
            MANAGER, "execution_ssh", "open_execution_ssh_session", {"session_id": "s1"}, forged_ctx
        ).allowed

        # 3. Mismatched operation (local list_execution_ssh_sessions or read_execution_ssh_session -> run_execution_ssh_command),
        #    mismatched agent_id, and mismatched task_id (work_id) cannot reuse a held use.
        g_scope = _grant_one_time(
            service,
            agent_type=ua_agent.named_agent_type,
            work_id=ua_agent.work_id,
            target=TargetRefV1(kind=TargetKind.TOOL, id="fn:execution_control"),
            level=AccessLevel.WRITE,
            uses=1,
        )
        op_local = "tool_call:ssh-local-list"
        with task_work("task-ssh-1"):
            set_agent_ref(ua_agent)
            try:
                assert decide_call(ua_agent, "list_execution_ssh_sessions", {}, operation_id=op_local).allowed
            finally:
                set_agent_ref(None)
        # Local-only list_execution_ssh_sessions use cannot be claimed by broker open_execution_ssh_session.
        assert not gate.check_broker_action(
            MANAGER, "execution_ssh", "open_execution_ssh_session", {"session_id": "s1"}, {**base_ctx, "call_operation_id": op_local}
        ).allowed
        assert repo.get(g_scope.grant_id).uses_remaining == 0

        g_open = _grant_one_time(
            service,
            agent_type=ua_agent.named_agent_type,
            work_id=ua_agent.work_id,
            target=TargetRefV1(kind=TargetKind.TOOL, id="fn:execution_control"),
            level=AccessLevel.WRITE,
            uses=1,
        )
        op_open = "tool_call:ssh-open-mismatch"
        with task_work("task-ssh-1"):
            set_agent_ref(ua_agent)
            try:
                assert decide_call(ua_agent, "open_execution_ssh_session", {"session_id": "s1"}, operation_id=op_open).allowed
            finally:
                set_agent_ref(None)
        # Wrong action (run instead of open) -> refused.
        assert not gate.check_broker_action(
            MANAGER, "execution_ssh", "run_execution_ssh_command", {"session_id": "s1", "command": "id"}, {**base_ctx, "call_operation_id": op_open}
        ).allowed
        # Wrong agent_id (another worker instance of same agent_type, same task) -> refused.
        other_agent_ctx = {**base_ctx, "agent_id": "agent-WebResearchAgent-other", "call_operation_id": op_open}
        assert not gate.check_broker_action(
            MANAGER, "execution_ssh", "open_execution_ssh_session", {"session_id": "s1"}, other_agent_ctx
        ).allowed
        # Wrong task (another signed task context / work_id) -> refused.
        other_signed = signed_task_token(OWNER.person_id, team_id=TEST_TEAM, roles=OWNER.roles, root_task_id="task-ssh-other")
        other_task_ctx = {
            **base_ctx,
            "task_id": "task-ssh-other",
            "task_context": other_signed.model_dump(mode="json"),
            "call_operation_id": op_open,
        }
        assert not gate.check_broker_action(
            MANAGER, "execution_ssh", "open_execution_ssh_session", {"session_id": "s1"}, other_task_ctx
        ).allowed
        # Legitimate matching call still succeeds once (none of the failed mismatches consumed or claimed it).
        assert gate.check_broker_action(
            MANAGER, "execution_ssh", "open_execution_ssh_session", {"session_id": "s1"}, {**base_ctx, "call_operation_id": op_open}
        ).allowed
        assert repo.get(g_open.grant_id).uses_remaining == 0

        # 4. Level check: 1-use READ grant spent by read_execution_ssh_session refuses broker WRITE action.
        g_read = _grant_one_time(
            service,
            agent_type=ua_agent.named_agent_type,
            work_id=ua_agent.work_id,
            target=TargetRefV1(kind=TargetKind.TOOL, id="fn:execution_control"),
            level=AccessLevel.READ,
            uses=1,
        )
        op_read = "tool_call:ssh-read-only"
        with task_work("task-ssh-1"):
            set_agent_ref(ua_agent)
            try:
                assert decide_call(ua_agent, "read_execution_ssh_session", {"session_id": "s1"}, operation_id=op_read).allowed
            finally:
                set_agent_ref(None)
        assert not gate.check_broker_action(
            MANAGER, "execution_ssh", "open_execution_ssh_session", {"session_id": "s1"}, {**base_ctx, "call_operation_id": op_read}
        ).allowed
        assert gate.check_broker_action(
            MANAGER, "execution_ssh", "read_execution_ssh_session", {"session_id": "s1"}, {**base_ctx, "call_operation_id": op_read}
        ).allowed
        assert repo.get(g_read.grant_id).uses_remaining == 0

        # 5. Mid-call revocation refuses fresh at the broker gate.
        g_rev = _grant_one_time(
            service,
            agent_type=ua_agent.named_agent_type,
            work_id=ua_agent.work_id,
            target=TargetRefV1(kind=TargetKind.TOOL, id="fn:execution_control"),
            level=AccessLevel.WRITE,
            uses=1,
        )
        op_rev = "tool_call:ssh-mid-revoke"
        with task_work("task-ssh-1"):
            set_agent_ref(ua_agent)
            try:
                assert decide_call(ua_agent, "open_execution_ssh_session", {"session_id": "s1"}, operation_id=op_rev).allowed
            finally:
                set_agent_ref(None)
        repo.revoke(g_rev.grant_id, actor=SubjectRefV1(kind=SubjectKind.USER, id=OWNER.person_id), at=datetime.now(timezone.utc))
        revoked_res = gate.check_broker_action(
            MANAGER, "execution_ssh", "open_execution_ssh_session", {"session_id": "s1"}, {**base_ctx, "call_operation_id": op_rev}
        )
        assert not revoked_res.allowed and revoked_res.reason_code == REASON_ACCESS_DENIED

        # 6. Mid-call block refuses fresh at the broker gate.
        _grant_one_time(
            service,
            agent_type=ua_agent.named_agent_type,
            work_id=ua_agent.work_id,
            target=TargetRefV1(kind=TargetKind.TOOL, id="fn:execution_control"),
            level=AccessLevel.WRITE,
            uses=1,
        )
        op_blk = "tool_call:ssh-mid-block"
        with task_work("task-ssh-1"):
            set_agent_ref(ua_agent)
            try:
                assert decide_call(ua_agent, "open_execution_ssh_session", {"session_id": "s1"}, operation_id=op_blk).allowed
            finally:
                set_agent_ref(None)
        service.grant_by_person(
            OWNER,
            GrantV1(
                grant_id="new",
                team_id=TEST_TEAM,
                kind=GrantKind.BLOCK,
                subject=SubjectRefV1(kind=SubjectKind.AGENT_TYPE, id=f"{TEST_TEAM}/{ua_agent.named_agent_type}"),
                target=TargetRefV1(kind=TargetKind.TOOL, id="fn:execution_control"),
                level=AccessLevel.READ,
                lifetime=GrantLifetime.UNTIL_REVOKED,
                granted_by=SubjectRefV1(kind=SubjectKind.USER, id=OWNER.person_id),
                created_at_utc=datetime.now(timezone.utc),
            ),
        )
        blocked_res = gate.check_broker_action(
            MANAGER, "execution_ssh", "open_execution_ssh_session", {"session_id": "s1"}, {**base_ctx, "call_operation_id": op_blk}
        )
        assert not blocked_res.allowed and blocked_res.reason_code == REASON_ACCESS_DENIED
        assert "blocked" in blocked_res.message.lower()

        # 7. Direct broker call without call_operation_id (no agent hook) still works normally.
        for g in repo.for_subjects(TEST_TEAM, [SubjectRefV1(kind=SubjectKind.AGENT_TYPE, id=f"{TEST_TEAM}/{ua_agent.named_agent_type}")]):
            if g.kind is GrantKind.BLOCK:
                repo.revoke(g.grant_id, actor=SubjectRefV1(kind=SubjectKind.USER, id=OWNER.person_id), at=datetime.now(timezone.utc))
        g_direct = _grant_one_time(
            service,
            agent_type=ua_agent.named_agent_type,
            work_id=ua_agent.work_id,
            target=TargetRefV1(kind=TargetKind.TOOL, id="fn:execution_control"),
            level=AccessLevel.WRITE,
            uses=1,
        )
        direct_res = gate.check_broker_action(
            MANAGER, "execution_ssh", "open_execution_ssh_session", {"session_id": "s1"}, base_ctx
        )
        assert direct_res.allowed
        assert repo.get(g_direct.grant_id).uses_remaining == 0
        direct_second = gate.check_broker_action(
            MANAGER, "execution_ssh", "open_execution_ssh_session", {"session_id": "s1"}, base_ctx
        )
        assert not direct_second.allowed and direct_second.reason_code == REASON_ACCESS_DENIED
    finally:
        cedar.close()
        forget_task_context_keys()


@needs_cedar
def test_c03f_broker_ssh_and_direct_broker_spend_person_one_time_grant_once(tmp_path: Path) -> None:
    """C03f/A2: Broker SSH claims both agent and person hook-held rows atomically; replays/forgeries/mismatches fail for both; direct broker calls spend person one-time grants once."""
    from custom_agents.access_runtime import decide_call
    from custom_messages.contracts.access_v2 import GrantLifetime
    from custom_tools.runtime_context import set_agent_ref, task_work
    from tests.broker_access_support import forget_task_context_keys, signed_task_token

    member = PersonPrincipal(MEMBER_ID, TEST_TEAM, ("member",))
    _storage, _layout, repo, service, gate, ua_agent, signed, cedar = _make_ssh_hook_and_gate(tmp_path, person=member)
    try:
        member_ctx = {
            "agent_id": ua_agent.id,
            "named_agent_type": ua_agent.named_agent_type,
            "team_id": TEST_TEAM,
            "task_id": "task-ssh-1",
            "canonical_user_id": member.person_id,
            "task_context": signed.model_dump(mode="json"),
        }

        def give(
            subject: SubjectRefV1,
            tool_id: str,
            *,
            level: AccessLevel = AccessLevel.WRITE,
            lifetime: GrantLifetime = GrantLifetime.ONE_TIME,
            uses: int | None = 1,
            for_person_id: str | None = None,
        ) -> GrantV1:
            return service.grant_by_person(
                OWNER,
                GrantV1(
                    grant_id="new",
                    team_id=TEST_TEAM,
                    subject=subject,
                    target=TargetRefV1(kind=TargetKind.TOOL, id=tool_id),
                    level=level,
                    lifetime=lifetime,
                    task_id=ua_agent.work_id if lifetime in {GrantLifetime.ONE_TIME, GrantLifetime.TASK} else None,
                    uses_remaining=uses if lifetime is GrantLifetime.ONE_TIME else None,
                    for_person_id=for_person_id,
                    granted_by=SubjectRefV1(kind=SubjectKind.USER, id=OWNER.person_id),
                    created_at_utc=datetime.now(timezone.utc),
                ),
            )

        worker_subject = SubjectRefV1(kind=SubjectKind.AGENT_TYPE, id=f"{TEST_TEAM}/{ua_agent.named_agent_type}")
        member_subject = SubjectRefV1(kind=SubjectKind.USER, id=member.person_id)

        # 1. Both agent and person hold 1-use grants on fn:execution_control:
        #    hook spends both under op_both; broker claims BOTH rows in one consume_all; replay is refused.
        g_agent = give(worker_subject, "fn:execution_control", for_person_id=member.person_id)
        g_person = give(member_subject, "fn:execution_control")
        op_both = "tool_call:ssh-both-1"
        with task_work("task-ssh-1"):
            set_agent_ref(ua_agent)
            try:
                hook_dec = decide_call(
                    ua_agent, "open_execution_ssh_session", {"session_id": "s1"}, operation_id=op_both
                )
            finally:
                set_agent_ref(None)
        assert hook_dec is not None and hook_dec.allowed
        assert set(hook_dec.consumed_grant_ids) == {g_agent.grant_id, g_person.grant_id}
        assert repo.get(g_agent.grant_id).uses_remaining == 0
        assert repo.get(g_person.grant_id).uses_remaining == 0

        first_broker = gate.check_broker_action(
            MANAGER,
            "execution_ssh",
            "open_execution_ssh_session",
            {"session_id": "s1"},
            {**member_ctx, "call_operation_id": op_both},
        )
        assert first_broker.allowed, (first_broker.reason_code, first_broker.message)
        assert len([e for e in repo.events(TEST_TEAM, grant_id=g_agent.grant_id) if e.kind == "grant_consumed"]) == 1
        assert len([e for e in repo.events(TEST_TEAM, grant_id=g_person.grant_id) if e.kind == "grant_consumed"]) == 1

        # Replaying the claimed operation_id is refused for both sides.
        replay_broker = gate.check_broker_action(
            MANAGER,
            "execution_ssh",
            "open_execution_ssh_session",
            {"session_id": "s1"},
            {**member_ctx, "call_operation_id": op_both},
        )
        assert not replay_broker.allowed and replay_broker.reason_code == REASON_ACCESS_DENIED

        # 2. Forged call_operation_id with a person one-time grant (agent holds reusable TASK grant):
        #    spends the person's 1 use on call 1 without recording a reusable held row -> call 2 refused.
        give(
            worker_subject,
            "fn:execution_control",
            lifetime=GrantLifetime.TASK,
            uses=None,
            for_person_id=member.person_id,
        )
        g_person_forged = give(member_subject, "fn:execution_control")
        forged_ctx = {**member_ctx, "call_operation_id": "tool_call:forged-person-ssh"}
        assert gate.check_broker_action(
            MANAGER, "execution_ssh", "open_execution_ssh_session", {"session_id": "s1"}, forged_ctx
        ).allowed
        assert repo.get(g_person_forged.grant_id).uses_remaining == 0
        assert not gate.check_broker_action(
            MANAGER, "execution_ssh", "open_execution_ssh_session", {"session_id": "s1"}, forged_ctx
        ).allowed

        # 3. Mismatched action, agent_id, or person_id cannot claim a person's hook-held row;
        #    the legitimate matching broker call still succeeds once.
        #    Use a TEAM one-time grant plus reusable worker TASK grants for both MEMBER and
        #    user-99 so the agent side passes for both people (without touching the TEAM grant)
        #    and user-99 also loads the TEAM grant on the person side — isolating person_id
        #    binding on op_scope's held row.
        team_subject = SubjectRefV1(kind=SubjectKind.TEAM, id=TEST_TEAM)
        give(
            worker_subject,
            "fn:execution_control",
            lifetime=GrantLifetime.TASK,
            uses=None,
            for_person_id="user-99",
        )
        g_person_scope = give(team_subject, "fn:execution_control")
        op_scope = "tool_call:ssh-person-scope"
        with task_work("task-ssh-1"):
            set_agent_ref(ua_agent)
            try:
                hook_scope = decide_call(
                    ua_agent, "open_execution_ssh_session", {"session_id": "s1"}, operation_id=op_scope
                )
            finally:
                set_agent_ref(None)
        assert hook_scope is not None and hook_scope.allowed
        assert hook_scope.consumed_grant_ids == (g_person_scope.grant_id,)
        # Wrong action (run instead of open) -> refused.
        assert not gate.check_broker_action(
            MANAGER,
            "execution_ssh",
            "run_execution_ssh_command",
            {"session_id": "s1", "command": "id"},
            {**member_ctx, "call_operation_id": op_scope},
        ).allowed
        # Wrong agent_id -> refused.
        assert not gate.check_broker_action(
            MANAGER,
            "execution_ssh",
            "open_execution_ssh_session",
            {"session_id": "s1"},
            {**member_ctx, "agent_id": "agent-other-worker", "call_operation_id": op_scope},
        ).allowed
        # Wrong person_id (another member with same agent_id, work_id, and shared TEAM grant
        # cannot claim MEMBER's hook-held row; refused on the person side, not the agent side).
        other_signed = signed_task_token(
            "user-99",
            team_id=TEST_TEAM,
            roles=("member",),
            root_task_id="task-ssh-1",
            request_id=ua_agent.work_id,
        )
        wrong_person_res = gate.check_broker_action(
            MANAGER,
            "execution_ssh",
            "open_execution_ssh_session",
            {"session_id": "s1"},
            {
                **member_ctx,
                "canonical_user_id": "user-99",
                "task_id": "task-ssh-1",
                "task_context": other_signed.model_dump(mode="json"),
                "call_operation_id": op_scope,
            },
        )
        assert not wrong_person_res.allowed and wrong_person_res.reason_code == REASON_ACCESS_DENIED
        assert "The person this task works for does not have" in wrong_person_res.message
        # Legitimate matching call claims the person's hook-held row once.
        assert gate.check_broker_action(
            MANAGER,
            "execution_ssh",
            "open_execution_ssh_session",
            {"session_id": "s1"},
            {**member_ctx, "call_operation_id": op_scope},
        ).allowed
        assert not gate.check_broker_action(
            MANAGER,
            "execution_ssh",
            "open_execution_ssh_session",
            {"session_id": "s1"},
            {**member_ctx, "call_operation_id": op_scope},
        ).allowed
        assert repo.get(g_person_scope.grant_id).uses_remaining == 0
        assert len([e for e in repo.events(TEST_TEAM, grant_id=g_person_scope.grant_id) if e.kind == "grant_consumed"]) == 1

        # 4. Direct non-SSH broker action without call_operation_id spends a person one-time grant once.
        give(
            worker_subject,
            "cli:bitwarden",
            level=AccessLevel.READ,
            lifetime=GrantLifetime.TASK,
            uses=None,
            for_person_id=member.person_id,
        )
        g_vault_person = give(member_subject, "cli:bitwarden", level=AccessLevel.READ)
        vault_first = gate.check_broker_action(
            MANAGER, "bitwarden", "credential.search", {"query": "x"}, member_ctx
        )
        vault_second = gate.check_broker_action(
            MANAGER, "bitwarden", "credential.search", {"query": "x"}, member_ctx
        )
        assert vault_first.allowed
        assert not vault_second.allowed and vault_second.reason_code == REASON_ACCESS_DENIED
        assert repo.get(g_vault_person.grant_id).uses_remaining == 0
        assert len([e for e in repo.events(TEST_TEAM, grant_id=g_vault_person.grant_id) if e.kind == "grant_consumed"]) == 1
    finally:
        cedar.close()
        forget_task_context_keys()


def test_broker_call_operation_id_allowlist_and_exact_operation_matching() -> None:
    """Only allowlisted broker-backed tools accept call_operation_id, with exact operation matching outside SSH probe."""

    from custom_messages.contracts.access_v2 import ClassificationSource, OperationResolutionV1
    from secure_tool_broker.access_gate import _allowed_hook_operations, _broker_call_operation_id

    ctx = {"call_operation_id": "  tool_call:op-123  "}

    for tool_id, op in (
        ("fn:execution_control", "open_execution_ssh_session"),
        ("http:exa", "route:search"),
        ("http:exa", "route:contents"),
        ("http:brave-search", "get"),
        ("http:crawl4ai", "route:crawl"),
        ("http:crawl4ai", "post"),
        ("procedure:tool_setup", "status"),
    ):
        res = OperationResolutionV1(
            tool_id=tool_id, operation=op, level=AccessLevel.READ, source=ClassificationSource.TRUSTED
        )
        assert _broker_call_operation_id(res, ctx) == "tool_call:op-123"
        assert _allowed_hook_operations(res) == (op,)

    # SSH host-key probe keeps its plan_execution_ssh_target alias.
    probe_res = OperationResolutionV1(
        tool_id="fn:execution_control",
        operation="probe_execution_ssh_host_key",
        level=AccessLevel.READ,
        source=ClassificationSource.TRUSTED,
    )
    assert _allowed_hook_operations(probe_res) == (
        "probe_execution_ssh_host_key",
        "plan_execution_ssh_target",
    )

    # Non-allowlisted tools ignore call_operation_id so secure_cli / MCP / other HTTP tools never claim hook rows.
    for tool_id, op in (
        ("cli:github", "issue.list"),
        ("http:github", "get"),
        ("procedure:credentials", "credential.get_metadata"),
        ("mcp:demo", "read"),
    ):
        res = OperationResolutionV1(
            tool_id=tool_id, operation=op, level=AccessLevel.READ, source=ClassificationSource.TRUSTED
        )
        assert _broker_call_operation_id(res, ctx) is None

    # Blank, non-string, and overlong ids are ignored.
    exa_res = OperationResolutionV1(
        tool_id="http:exa", operation="route:search", level=AccessLevel.READ, source=ClassificationSource.TRUSTED
    )
    assert _broker_call_operation_id(exa_res, {"call_operation_id": "   "}) is None
    assert _broker_call_operation_id(exa_res, {"call_operation_id": 123}) is None
    assert _broker_call_operation_id(exa_res, {"call_operation_id": "x" * 257}) is None


def test_web_research_and_tool_setup_broker_gate_forgery_replay_and_fresh_cedar(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A1 + C01 + A2: BrokerAccessGate rejects cross-tool/task/agent/replayed ids, checks Cedar fresh, and keeps direct callers working."""

    from types import SimpleNamespace

    from access_catalog.catalog import load_catalog
    from access_control.standard_grants import (
        INTERNET_SET,
        TEAM_LEAD_RUNTIME_SET,
        standard_grants as real_standard_grants,
    )
    from custom_agents import access_runtime
    from custom_agents.access_runtime import decide_call
    from custom_messages.contracts.access_v2 import GrantKind, GrantLifetime
    from custom_tools.broker_web_requests import WEB_REQUEST_ACTION, WEB_REQUEST_PROVIDER
    from custom_tools.call_arg_rules import BRAVE_WEB_SEARCH_URL, EXA_CONTENTS_URL, EXA_SEARCH_URL
    from custom_tools.runtime_context import set_agent_ref, task_work
    from tests.broker_access_support import (
        forget_task_context_keys,
        signed_task_token,
        use_broker_authority_verifier,
    )

    if not BINARY.is_file():
        pytest.skip("build ua-cedar-authorizer first (cargo build)")

    forget_task_context_keys()
    verifier = use_broker_authority_verifier()
    access_runtime._runtime_access.cache_clear()
    monkeypatch.setenv("SECURE_TOOL_BROKER_CREDENTIAL_CATALOG_DB_PATH", str(tmp_path / "credential_catalog.db"))
    monkeypatch.setattr(
        "access_control.decisions.standard_grants",
        lambda team_id: [
            g
            for g in real_standard_grants(team_id)
            if not (g.target.kind is TargetKind.TOOL_SET and g.target.id in {INTERNET_SET, TEAM_LEAD_RUNTIME_SET})
        ],
    )
    storage = resolve_storage_settings({"backend": "sqlite", "sqlite": {"path": str(tmp_path / "access.db")}})
    repo = AccessRepository(storage)
    catalog = load_catalog(None)
    cedar = CedarAccessClient(binary=str(BINARY))
    try:
        service = AccessService(store=repo, catalog=catalog, cedar=cedar, team_id=TEST_TEAM)
        gate = BrokerAccessGate(
            catalogs=CatalogSource(None),
            verifier=verifier,
            team_id=TEST_TEAM,
            access=service,
            links=repo,
        )
        for link_id, tool_id in (("link_exa_bg", "http:exa"), ("link_brave_bg", "http:brave-search")):
            _make_link(
                repo,
                link_id=link_id,
                tool_id=tool_id,
                owner_kind="team",
                owner_id=TEST_TEAM,
                injections=catalog.tools[tool_id].credential_injections,
            )

        signed_w = signed_task_token(OWNER.person_id, team_id=TEST_TEAM, roles=OWNER.roles, root_task_id="task-web-bg")
        meta_w = SimpleNamespace(gateway_context=SimpleNamespace(task_context=signed_w), conversation_id="conv-web-bg")
        worker_agent = SimpleNamespace(
            id="agent-WebResearchAgent-1",
            named_agent_type="WebResearchAgent",
            team_id=TEST_TEAM,
            is_team_lead=False,
            access_role="worker",
            authorization_config={"enabled": True, "cedar_binary_path": str(BINARY)},
            task_manager=SimpleNamespace(
                storage_settings=storage,
                current_task_id="task-web-bg",
                get_task_info=lambda _tid: SimpleNamespace(meta=meta_w),
                add_task_terminal_callback=lambda _cb: None,
                add_task_release_callback=lambda _cb: None,
            ),
            instance_root=None,
            work_id=signed_w.bound_to.request_id,
        )
        worker_ctx = {
            "agent_id": worker_agent.id,
            "named_agent_type": worker_agent.named_agent_type,
            "task_id": "task-web-bg",
            "team_id": TEST_TEAM,
            "canonical_user_id": OWNER.person_id,
            "principal_type": "user",
            "task_context": signed_w.model_dump(mode="json"),
        }

        def _grant_worker(kind: TargetKind, target_id: str, uses: int) -> GrantV1:
            return service.grant_by_person(
                OWNER,
                GrantV1(
                    grant_id="new",
                    team_id=TEST_TEAM,
                    subject=SubjectRefV1(kind=SubjectKind.AGENT_TYPE, id=f"{TEST_TEAM}/{worker_agent.named_agent_type}"),
                    target=TargetRefV1(kind=kind, id=target_id),
                    level=AccessLevel.READ,
                    lifetime=GrantLifetime.ONE_TIME,
                    task_id=worker_agent.work_id,
                    uses_remaining=uses,
                    for_person_id=OWNER.person_id,
                    granted_by=SubjectRefV1(kind=SubjectKind.USER, id=OWNER.person_id),
                    created_at_utc=datetime.now(timezone.utc),
                ),
            )

        def _clear_worker_grants() -> None:
            subj = SubjectRefV1(kind=SubjectKind.AGENT_TYPE, id=f"{TEST_TEAM}/{worker_agent.named_agent_type}")
            for g in repo.for_subjects(TEST_TEAM, [subj]):
                if g.status.value == "active":
                    repo.revoke(g.grant_id, actor=SubjectRefV1(kind=SubjectKind.USER, id=OWNER.person_id), at=datetime.now(timezone.utc))

        def _row_claimed_at(grant_id: str, op_id: str) -> str | None:
            with repo._connect() as conn:
                row = conn.execute(
                    "SELECT broker_claimed_at FROM access_grant_uses WHERE grant_id = ? AND operation_id = ?",
                    (grant_id, op_id),
                ).fetchone()
            return None if row is None else row["broker_claimed_at"]

        # 1. C01 case 1: Different backing tool (and different route) in the same task never reuses an exa_search row.
        g_set_cross = _grant_worker(TargetKind.TOOL_SET, INTERNET_SET, uses=1)
        op_exa = "tool_call:exa-cross-1"
        with task_work("task-web-bg"):
            set_agent_ref(worker_agent)
            try:
                assert decide_call(worker_agent, "exa_search", {"query": "q"}, operation_id=op_exa).allowed
            finally:
                set_agent_ref(None)
        assert repo.get(g_set_cross.grant_id).uses_remaining == 0
        # Present exa_search's op_id on a Brave GET request -> refused; exa row stays unclaimed.
        brave_cross = gate.check_broker_action(
            MANAGER,
            WEB_REQUEST_PROVIDER,
            WEB_REQUEST_ACTION,
            {"method": "GET", "url": BRAVE_WEB_SEARCH_URL},
            {**worker_ctx, "call_operation_id": op_exa},
        )
        assert not brave_cross.allowed and brave_cross.reason_code == REASON_ACCESS_DENIED
        # Present exa_search's op_id on an Exa /contents request (wrong route) -> refused; exa row stays unclaimed.
        contents_cross = gate.check_broker_action(
            MANAGER,
            WEB_REQUEST_PROVIDER,
            WEB_REQUEST_ACTION,
            {"method": "POST", "url": EXA_CONTENTS_URL},
            {**worker_ctx, "call_operation_id": op_exa},
        )
        assert not contents_cross.allowed and contents_cross.reason_code == REASON_ACCESS_DENIED
        assert _row_claimed_at(g_set_cross.grant_id, op_exa) is None

        # 2. C01 case 3: Id from another agent or another task cannot claim the row; legitimate call still claims it.
        other_agent_res = gate.check_broker_action(
            MANAGER,
            WEB_REQUEST_PROVIDER,
            WEB_REQUEST_ACTION,
            {"method": "POST", "url": EXA_SEARCH_URL},
            {**worker_ctx, "agent_id": "agent-WebResearchAgent-other", "call_operation_id": op_exa},
        )
        assert not other_agent_res.allowed and other_agent_res.reason_code == REASON_ACCESS_DENIED
        other_signed = signed_task_token(OWNER.person_id, team_id=TEST_TEAM, roles=OWNER.roles, root_task_id="task-web-other")
        other_task_res = gate.check_broker_action(
            MANAGER,
            WEB_REQUEST_PROVIDER,
            WEB_REQUEST_ACTION,
            {"method": "POST", "url": EXA_SEARCH_URL},
            {
                **worker_ctx,
                "task_id": "task-web-other",
                "task_context": other_signed.model_dump(mode="json"),
                "call_operation_id": op_exa,
            },
        )
        assert not other_task_res.allowed and other_task_res.reason_code == REASON_ACCESS_DENIED
        assert _row_claimed_at(g_set_cross.grant_id, op_exa) is None
        # Matching Exa /search request succeeds and claims the row.
        ok_exa = gate.check_broker_action(
            MANAGER,
            WEB_REQUEST_PROVIDER,
            WEB_REQUEST_ACTION,
            {"method": "POST", "url": EXA_SEARCH_URL},
            {**worker_ctx, "call_operation_id": op_exa},
        )
        assert ok_exa.allowed
        assert _row_claimed_at(g_set_cross.grant_id, op_exa) is not None

        # 3. C01 case 2: Replaying an already-claimed op_id on a 2-use grant spends fresh and keeps the claimed row unchanged.
        _clear_worker_grants()
        g_replay = _grant_worker(TargetKind.TOOL_SET, INTERNET_SET, uses=2)
        op_replay = "tool_call:exa-replay-2use"
        with task_work("task-web-bg"):
            set_agent_ref(worker_agent)
            try:
                assert decide_call(worker_agent, "exa_search", {"query": "q"}, operation_id=op_replay).allowed
            finally:
                set_agent_ref(None)
        assert repo.get(g_replay.grant_id).uses_remaining == 1
        first_claim = gate.check_broker_action(
            MANAGER,
            WEB_REQUEST_PROVIDER,
            WEB_REQUEST_ACTION,
            {"method": "POST", "url": EXA_SEARCH_URL},
            {**worker_ctx, "call_operation_id": op_replay},
        )
        assert first_claim.allowed
        assert repo.get(g_replay.grant_id).uses_remaining == 1
        claimed_ts = _row_claimed_at(g_replay.grant_id, op_replay)
        assert claimed_ts is not None
        # Replay with the same already-claimed op_id -> spends fresh (uses_remaining 1 -> 0) and leaves claimed_ts unchanged.
        second_replay = gate.check_broker_action(
            MANAGER,
            WEB_REQUEST_PROVIDER,
            WEB_REQUEST_ACTION,
            {"method": "POST", "url": EXA_SEARCH_URL},
            {**worker_ctx, "call_operation_id": op_replay},
        )
        assert second_replay.allowed
        assert repo.get(g_replay.grant_id).uses_remaining == 0
        assert _row_claimed_at(g_replay.grant_id, op_replay) == claimed_ts
        # Third replay with exhausted grant -> refused.
        third_replay = gate.check_broker_action(
            MANAGER,
            WEB_REQUEST_PROVIDER,
            WEB_REQUEST_ACTION,
            {"method": "POST", "url": EXA_SEARCH_URL},
            {**worker_ctx, "call_operation_id": op_replay},
        )
        assert not third_replay.allowed and third_replay.reason_code == REASON_ACCESS_DENIED

        # 4. Mid-call revocation and mid-call block refuse fresh at the broker gate.
        _clear_worker_grants()
        g_rev = _grant_worker(TargetKind.TOOL_SET, INTERNET_SET, uses=2)
        op_rev = "tool_call:exa-mid-rev"
        with task_work("task-web-bg"):
            set_agent_ref(worker_agent)
            try:
                assert decide_call(worker_agent, "exa_search", {"query": "q"}, operation_id=op_rev).allowed
            finally:
                set_agent_ref(None)
        repo.revoke(g_rev.grant_id, actor=SubjectRefV1(kind=SubjectKind.USER, id=OWNER.person_id), at=datetime.now(timezone.utc))
        rev_res = gate.check_broker_action(
            MANAGER,
            WEB_REQUEST_PROVIDER,
            WEB_REQUEST_ACTION,
            {"method": "POST", "url": EXA_SEARCH_URL},
            {**worker_ctx, "call_operation_id": op_rev},
        )
        assert not rev_res.allowed and rev_res.reason_code == REASON_ACCESS_DENIED

        _clear_worker_grants()
        _grant_worker(TargetKind.TOOL_SET, INTERNET_SET, uses=2)
        op_blk = "tool_call:exa-mid-blk"
        with task_work("task-web-bg"):
            set_agent_ref(worker_agent)
            try:
                assert decide_call(worker_agent, "exa_search", {"query": "q"}, operation_id=op_blk).allowed
            finally:
                set_agent_ref(None)
        service.grant_by_person(
            OWNER,
            GrantV1(
                grant_id="new",
                team_id=TEST_TEAM,
                kind=GrantKind.BLOCK,
                subject=SubjectRefV1(kind=SubjectKind.AGENT_TYPE, id=f"{TEST_TEAM}/{worker_agent.named_agent_type}"),
                target=TargetRefV1(kind=TargetKind.TOOL, id="http:exa"),
                level=AccessLevel.READ,
                lifetime=GrantLifetime.UNTIL_REVOKED,
                granted_by=SubjectRefV1(kind=SubjectKind.USER, id=OWNER.person_id),
                created_at_utc=datetime.now(timezone.utc),
            ),
        )
        blk_res = gate.check_broker_action(
            MANAGER,
            WEB_REQUEST_PROVIDER,
            WEB_REQUEST_ACTION,
            {"method": "POST", "url": EXA_SEARCH_URL},
            {**worker_ctx, "call_operation_id": op_blk},
        )
        assert not blk_res.allowed and blk_res.reason_code == REASON_ACCESS_DENIED
        assert "blocked" in blk_res.message.lower()

        # 5. Direct broker caller without call_operation_id still spends normally once per call (A2).
        _clear_worker_grants()
        g_direct = _grant_worker(TargetKind.TOOL, "http:exa", uses=1)
        direct_ok = gate.check_broker_action(
            MANAGER, WEB_REQUEST_PROVIDER, WEB_REQUEST_ACTION, {"method": "POST", "url": EXA_SEARCH_URL}, worker_ctx
        )
        assert direct_ok.allowed and repo.get(g_direct.grant_id).uses_remaining == 0
        direct_denied = gate.check_broker_action(
            MANAGER, WEB_REQUEST_PROVIDER, WEB_REQUEST_ACTION, {"method": "POST", "url": EXA_SEARCH_URL}, worker_ctx
        )
        assert not direct_denied.allowed and direct_denied.reason_code == REASON_ACCESS_DENIED

        # 6. procedure:tool_setup: forged op_id never reuses a held row, mid-call block refuses, direct call works.
        signed_l = signed_task_token(OWNER.person_id, team_id=TEST_TEAM, roles=OWNER.roles, root_task_id="task-lead-bg")
        meta_l = SimpleNamespace(gateway_context=SimpleNamespace(task_context=signed_l), conversation_id="conv-lead-bg")
        lead_agent = SimpleNamespace(
            id="agent-TeamArchitect-1",
            named_agent_type="TeamArchitect",
            team_id=TEST_TEAM,
            is_team_lead=True,
            access_role="team_lead",
            authorization_config={"enabled": True, "cedar_binary_path": str(BINARY)},
            task_manager=SimpleNamespace(
                storage_settings=storage,
                current_task_id="task-lead-bg",
                get_task_info=lambda _tid: SimpleNamespace(meta=meta_l),
                add_task_terminal_callback=lambda _cb: None,
                add_task_release_callback=lambda _cb: None,
            ),
            instance_root=None,
            work_id=signed_l.bound_to.request_id,
        )
        lead_ctx = {
            "agent_id": lead_agent.id,
            "named_agent_type": lead_agent.named_agent_type,
            "task_id": "task-lead-bg",
            "team_id": TEST_TEAM,
            "canonical_user_id": OWNER.person_id,
            "principal_type": "user",
            "task_context": signed_l.model_dump(mode="json"),
        }
        g_setup = service.grant_by_person(
            OWNER,
            GrantV1(
                grant_id="new",
                team_id=TEST_TEAM,
                subject=SubjectRefV1(kind=SubjectKind.AGENT_TYPE, id=f"{TEST_TEAM}/TeamArchitect"),
                target=TargetRefV1(kind=TargetKind.TOOL_SET, id=TEAM_LEAD_RUNTIME_SET),
                level=AccessLevel.WRITE,
                lifetime=GrantLifetime.ONE_TIME,
                task_id=lead_agent.work_id,
                uses_remaining=2,
                for_person_id=OWNER.person_id,
                granted_by=SubjectRefV1(kind=SubjectKind.USER, id=OWNER.person_id),
                created_at_utc=datetime.now(timezone.utc),
            ),
        )
        op_setup = "tool_call:setup-bg-1"
        with task_work("task-lead-bg"):
            set_agent_ref(lead_agent)
            try:
                assert decide_call(lead_agent, "set_up_tools", {"tool_ids": ["http:exa"], "level": "read"}, operation_id=op_setup).allowed
            finally:
                set_agent_ref(None)
        assert repo.get(g_setup.grant_id).uses_remaining == 1
        # Other agent cannot claim TeamArchitect's held procedure:tool_setup row.
        setup_other = gate.check_broker_action(
            MANAGER,
            "tool_setup",
            "status",
            {"tool_ids": ["http:exa"]},
            {**lead_ctx, "agent_id": "agent-TeamArchitect-other", "call_operation_id": op_setup},
        )
        # Note: other agent still has 1 remaining use on the AGENT_TYPE grant, so it spends fresh instead of claiming op_setup!
        assert setup_other.allowed
        assert repo.get(g_setup.grant_id).uses_remaining == 0
        assert _row_claimed_at(g_setup.grant_id, op_setup) is None
        # Legitimate agent now claims op_setup without needing a remaining use.
        setup_claim = gate.check_broker_action(
            MANAGER,
            "tool_setup",
            "status",
            {"tool_ids": ["http:exa"]},
            {**lead_ctx, "call_operation_id": op_setup},
        )
        assert setup_claim.allowed
        assert _row_claimed_at(g_setup.grant_id, op_setup) is not None
        # Replaying op_setup now refuses because uses_remaining == 0 and the row is claimed.
        setup_replay = gate.check_broker_action(
            MANAGER,
            "tool_setup",
            "status",
            {"tool_ids": ["http:exa"]},
            {**lead_ctx, "call_operation_id": op_setup},
        )
        assert not setup_replay.allowed and setup_replay.reason_code == REASON_ACCESS_DENIED
    finally:
        cedar.close()
        access_runtime._runtime_access.cache_clear()
        forget_task_context_keys()


@needs_cedar
def test_person_one_time_grant_broker_claim_once_and_agent_binding_across_web_setup_and_ssh(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Combined #284+#285: person-side one-time grants spent by the hook for web research, set_up_tools, and SSH are claimed once by the broker, and another agent type's bound person grant is never used."""

    from datetime import timedelta
    from types import SimpleNamespace

    from access_catalog.catalog import load_catalog
    from access_control.standard_grants import (
        INTERNET_SET,
        TEAM_LEAD_RUNTIME_SET,
        standard_grants as real_standard_grants,
    )
    from custom_agents import access_runtime
    from custom_agents.access_runtime import decide_call
    from custom_messages.contracts.access_v2 import GrantLifetime
    from custom_tools.broker_web_requests import WEB_REQUEST_ACTION, WEB_REQUEST_PROVIDER
    from custom_tools.call_arg_rules import EXA_SEARCH_URL
    from custom_tools.runtime_context import set_agent_ref, task_work
    from tests.broker_access_support import (
        forget_task_context_keys,
        signed_task_token,
        use_broker_authority_verifier,
    )

    forget_task_context_keys()
    verifier = use_broker_authority_verifier()
    access_runtime._runtime_access.cache_clear()
    monkeypatch.setenv("SECURE_TOOL_BROKER_CREDENTIAL_CATALOG_DB_PATH", str(tmp_path / "credential_catalog.db"))
    monkeypatch.setattr(
        "access_control.decisions.standard_grants",
        lambda team_id: [
            g
            for g in real_standard_grants(team_id)
            if not (g.target.kind is TargetKind.TOOL_SET and g.target.id in {INTERNET_SET, TEAM_LEAD_RUNTIME_SET})
        ],
    )
    storage = resolve_storage_settings({"backend": "sqlite", "sqlite": {"path": str(tmp_path / "access.db")}})
    repo = AccessRepository(storage)
    catalog = load_catalog(None)
    cedar = CedarAccessClient(binary=str(BINARY))
    try:
        service = AccessService(store=repo, catalog=catalog, cedar=cedar, team_id=TEST_TEAM)
        gate = BrokerAccessGate(
            catalogs=CatalogSource(None),
            verifier=verifier,
            team_id=TEST_TEAM,
            access=service,
            links=repo,
        )
        _make_link(
            repo,
            link_id="link_exa_combined",
            tool_id="http:exa",
            owner_kind="team",
            owner_id=TEST_TEAM,
            injections=catalog.tools["http:exa"].credential_injections,
        )

        member = PersonPrincipal(MEMBER_ID, TEST_TEAM, ("member",))
        member_subject = SubjectRefV1(kind=SubjectKind.USER, id=member.person_id)
        signed = signed_task_token(member.person_id, team_id=TEST_TEAM, roles=member.roles, root_task_id="task-comb-1")
        meta = SimpleNamespace(gateway_context=SimpleNamespace(task_context=signed), conversation_id="conv-comb-1")

        def _make_agent(agent_type: str, *, lead: bool) -> SimpleNamespace:
            return SimpleNamespace(
                id=f"agent-{agent_type}-1",
                named_agent_type=agent_type,
                team_id=TEST_TEAM,
                is_team_lead=lead,
                access_role="team_lead" if lead else "worker",
                authorization_config={"enabled": True, "cedar_binary_path": str(BINARY)},
                task_manager=SimpleNamespace(
                    storage_settings=storage,
                    current_task_id="task-comb-1",
                    get_task_info=lambda _tid: SimpleNamespace(meta=meta),
                    add_task_terminal_callback=lambda _cb: None,
                    add_task_release_callback=lambda _cb: None,
                ),
                instance_root=None,
                work_id=signed.bound_to.request_id,
            )

        worker = _make_agent("WebResearchAgent", lead=False)
        lead = _make_agent("TeamArchitect", lead=True)
        worker_subject = SubjectRefV1(kind=SubjectKind.AGENT_TYPE, id=f"{TEST_TEAM}/{worker.named_agent_type}")
        lead_subject = SubjectRefV1(kind=SubjectKind.AGENT_TYPE, id=f"{TEST_TEAM}/{lead.named_agent_type}")

        def _ctx(agent: SimpleNamespace) -> dict[str, object]:
            return {
                "agent_id": agent.id,
                "named_agent_type": agent.named_agent_type,
                "task_id": "task-comb-1",
                "team_id": TEST_TEAM,
                "canonical_user_id": member.person_id,
                "principal_type": "user",
                "task_context": signed.model_dump(mode="json"),
            }

        worker_ctx = _ctx(worker)
        lead_ctx = _ctx(lead)
        base_time = datetime.now(timezone.utc)

        def _give(
            subject: SubjectRefV1,
            kind: TargetKind,
            target_id: str,
            *,
            level: AccessLevel = AccessLevel.READ,
            lifetime: GrantLifetime = GrantLifetime.ONE_TIME,
            uses: int | None = 1,
            for_person_id: str | None = None,
            for_agent_type: str | None = None,
            offset_seconds: int = 0,
        ) -> GrantV1:
            return service.grant_by_person(
                OWNER,
                GrantV1(
                    grant_id="new",
                    team_id=TEST_TEAM,
                    subject=subject,
                    target=TargetRefV1(kind=kind, id=target_id),
                    level=level,
                    lifetime=lifetime,
                    task_id=worker.work_id if lifetime in {GrantLifetime.ONE_TIME, GrantLifetime.TASK} else None,
                    uses_remaining=uses if lifetime is GrantLifetime.ONE_TIME else None,
                    for_person_id=for_person_id,
                    for_agent_type=for_agent_type,
                    granted_by=SubjectRefV1(kind=SubjectKind.USER, id=OWNER.person_id),
                    created_at_utc=base_time + timedelta(seconds=offset_seconds),
                ),
            )

        def _use_rows(grant_id: str) -> list[dict[str, object]]:
            with repo._connect() as conn:
                rows = conn.execute(
                    "SELECT operation_id, tool_id, operation, broker_claimed_at "
                    "FROM access_grant_uses WHERE grant_id = ? ORDER BY used_at",
                    (grant_id,),
                ).fetchall()
                return [dict(r) for r in rows]

        def _consumed_count(grant_id: str) -> int:
            return len([e for e in repo.events(TEST_TEAM, grant_id=grant_id) if e.kind == "grant_consumed"])

        # Give agents reusable task access so every one-time spend below is strictly on the person side.
        _give(worker_subject, TargetKind.TOOL_SET, INTERNET_SET, lifetime=GrantLifetime.TASK, uses=None, for_person_id=member.person_id)
        _give(worker_subject, TargetKind.TOOL, "fn:execution_control", level=AccessLevel.WRITE, lifetime=GrantLifetime.TASK, uses=None, for_person_id=member.person_id)
        _give(lead_subject, TargetKind.TOOL_SET, TEAM_LEAD_RUNTIME_SET, level=AccessLevel.WRITE, lifetime=GrantLifetime.TASK, uses=None, for_person_id=member.person_id)

        # --- 1. Web research (exa_search -> http:exa#route:search) ---
        # Older person grant tied to TeamArchitect must NOT be used by WebResearchAgent.
        g_web_other = _give(
            member_subject, TargetKind.TOOL_SET, INTERNET_SET, uses=1, for_agent_type=lead.named_agent_type, offset_seconds=0
        )
        # With only TeamArchitect's bound person grant, both hook and direct broker refuse for WebResearchAgent.
        with task_work("task-comb-1"):
            set_agent_ref(worker)
            try:
                hook_denied_web = decide_call(worker, "exa_search", {"query": "denied"}, operation_id="tool_call:comb-web-deny")
            finally:
                set_agent_ref(None)
        assert hook_denied_web is not None and not hook_denied_web.allowed
        broker_denied_web = gate.check_broker_action(
            MANAGER,
            WEB_REQUEST_PROVIDER,
            WEB_REQUEST_ACTION,
            {"method": "POST", "url": EXA_SEARCH_URL},
            worker_ctx,
        )
        assert not broker_denied_web.allowed and broker_denied_web.reason_code == REASON_ACCESS_DENIED
        assert repo.get(g_web_other.grant_id).uses_remaining == 1
        assert _consumed_count(g_web_other.grant_id) == 0

        # Grant WebResearchAgent a 2-use agent-bound person grant on tool_set:internet.
        g_web_worker = _give(
            member_subject, TargetKind.TOOL_SET, INTERNET_SET, uses=2, for_agent_type=worker.named_agent_type, offset_seconds=10
        )
        op_web = "tool_call:comb-web-1"
        with task_work("task-comb-1"):
            set_agent_ref(worker)
            try:
                hook_web = decide_call(worker, "exa_search", {"query": "bound"}, operation_id=op_web)
            finally:
                set_agent_ref(None)
        assert hook_web is not None and hook_web.allowed
        assert repo.get(g_web_worker.grant_id).uses_remaining == 1
        assert repo.get(g_web_other.grant_id).uses_remaining == 1
        rows_web = _use_rows(g_web_worker.grant_id)
        assert len(rows_web) == 1
        assert (rows_web[0]["tool_id"], rows_web[0]["operation"]) == ("http:exa", "route:search")
        assert rows_web[0]["broker_claimed_at"] is None

        # Broker claims the hook-held person use ONCE — no second spend on the person side.
        broker_web = gate.check_broker_action(
            MANAGER,
            WEB_REQUEST_PROVIDER,
            WEB_REQUEST_ACTION,
            {"method": "POST", "url": EXA_SEARCH_URL},
            {**worker_ctx, "call_operation_id": op_web},
        )
        assert broker_web.allowed, (broker_web.reason_code, broker_web.message)
        assert repo.get(g_web_worker.grant_id).uses_remaining == 1
        assert _consumed_count(g_web_worker.grant_id) == 1
        assert _use_rows(g_web_worker.grant_id)[0]["broker_claimed_at"] is not None
        assert repo.get(g_web_other.grant_id).uses_remaining == 1
        assert _consumed_count(g_web_other.grant_id) == 0

        # Spend the 2nd use via hook + broker, then verify replaying op_web is refused (0 uses left, row claimed).
        op_web_2 = "tool_call:comb-web-2"
        with task_work("task-comb-1"):
            set_agent_ref(worker)
            try:
                assert decide_call(worker, "exa_search", {"query": "second"}, operation_id=op_web_2).allowed
            finally:
                set_agent_ref(None)
        assert repo.get(g_web_worker.grant_id).uses_remaining == 0
        broker_web_2 = gate.check_broker_action(
            MANAGER,
            WEB_REQUEST_PROVIDER,
            WEB_REQUEST_ACTION,
            {"method": "POST", "url": EXA_SEARCH_URL},
            {**worker_ctx, "call_operation_id": op_web_2},
        )
        assert broker_web_2.allowed
        replay_web = gate.check_broker_action(
            MANAGER,
            WEB_REQUEST_PROVIDER,
            WEB_REQUEST_ACTION,
            {"method": "POST", "url": EXA_SEARCH_URL},
            {**worker_ctx, "call_operation_id": op_web_2},
        )
        assert not replay_web.allowed and replay_web.reason_code == REASON_ACCESS_DENIED
        assert repo.get(g_web_other.grant_id).uses_remaining == 1

        # --- 2. Tool setup (set_up_tools -> procedure:tool_setup#status) ---
        g_setup_other = _give(
            member_subject,
            TargetKind.TOOL_SET,
            TEAM_LEAD_RUNTIME_SET,
            level=AccessLevel.WRITE,
            uses=1,
            for_agent_type=worker.named_agent_type,
            offset_seconds=20,
        )
        g_setup_lead = _give(
            member_subject,
            TargetKind.TOOL_SET,
            TEAM_LEAD_RUNTIME_SET,
            level=AccessLevel.WRITE,
            uses=2,
            for_agent_type=lead.named_agent_type,
            offset_seconds=30,
        )
        op_setup = "tool_call:comb-setup-1"
        with task_work("task-comb-1"):
            set_agent_ref(lead)
            try:
                hook_setup = decide_call(
                    lead, "set_up_tools", {"tool_ids": ["http:exa"], "level": "read"}, operation_id=op_setup
                )
            finally:
                set_agent_ref(None)
        assert hook_setup is not None and hook_setup.allowed
        assert repo.get(g_setup_lead.grant_id).uses_remaining == 1
        assert repo.get(g_setup_other.grant_id).uses_remaining == 1
        rows_setup = _use_rows(g_setup_lead.grant_id)
        assert len(rows_setup) == 1
        assert (rows_setup[0]["tool_id"], rows_setup[0]["operation"]) == ("procedure:tool_setup", "status")
        assert rows_setup[0]["broker_claimed_at"] is None

        broker_setup = gate.check_broker_action(
            MANAGER,
            "tool_setup",
            "status",
            {"tool_ids": ["http:exa"]},
            {**lead_ctx, "call_operation_id": op_setup},
        )
        assert broker_setup.allowed, (broker_setup.reason_code, broker_setup.message)
        assert repo.get(g_setup_lead.grant_id).uses_remaining == 1
        assert _consumed_count(g_setup_lead.grant_id) == 1
        assert _use_rows(g_setup_lead.grant_id)[0]["broker_claimed_at"] is not None
        assert repo.get(g_setup_other.grant_id).uses_remaining == 1
        assert _consumed_count(g_setup_other.grant_id) == 0

        # --- 3. Execution SSH (open_execution_ssh_session -> fn:execution_control) ---
        g_ssh_other = _give(
            member_subject,
            TargetKind.TOOL,
            "fn:execution_control",
            level=AccessLevel.WRITE,
            uses=1,
            for_agent_type=lead.named_agent_type,
            offset_seconds=40,
        )
        with task_work("task-comb-1"):
            set_agent_ref(worker)
            try:
                hook_denied_ssh = decide_call(
                    worker, "open_execution_ssh_session", {"session_id": "s-deny"}, operation_id="tool_call:comb-ssh-deny"
                )
            finally:
                set_agent_ref(None)
        assert hook_denied_ssh is not None and not hook_denied_ssh.allowed
        broker_denied_ssh = gate.check_broker_action(
            MANAGER,
            "execution_ssh",
            "open_execution_ssh_session",
            {"session_id": "s-deny"},
            worker_ctx,
        )
        assert not broker_denied_ssh.allowed and broker_denied_ssh.reason_code == REASON_ACCESS_DENIED
        assert repo.get(g_ssh_other.grant_id).uses_remaining == 1

        g_ssh_worker = _give(
            member_subject,
            TargetKind.TOOL,
            "fn:execution_control",
            level=AccessLevel.WRITE,
            uses=2,
            for_agent_type=worker.named_agent_type,
            offset_seconds=50,
        )
        op_ssh = "tool_call:comb-ssh-1"
        with task_work("task-comb-1"):
            set_agent_ref(worker)
            try:
                hook_ssh = decide_call(
                    worker, "open_execution_ssh_session", {"session_id": "s-ok"}, operation_id=op_ssh
                )
            finally:
                set_agent_ref(None)
        assert hook_ssh is not None and hook_ssh.allowed
        assert repo.get(g_ssh_worker.grant_id).uses_remaining == 1
        assert repo.get(g_ssh_other.grant_id).uses_remaining == 1
        rows_ssh = _use_rows(g_ssh_worker.grant_id)
        assert len(rows_ssh) == 1
        assert (rows_ssh[0]["tool_id"], rows_ssh[0]["operation"]) == ("fn:execution_control", "open_execution_ssh_session")
        assert rows_ssh[0]["broker_claimed_at"] is None

        broker_ssh = gate.check_broker_action(
            MANAGER,
            "execution_ssh",
            "open_execution_ssh_session",
            {"session_id": "s-ok"},
            {**worker_ctx, "call_operation_id": op_ssh},
        )
        assert broker_ssh.allowed, (broker_ssh.reason_code, broker_ssh.message)
        assert repo.get(g_ssh_worker.grant_id).uses_remaining == 1
        assert _consumed_count(g_ssh_worker.grant_id) == 1
        assert _use_rows(g_ssh_worker.grant_id)[0]["broker_claimed_at"] is not None
        assert repo.get(g_ssh_other.grant_id).uses_remaining == 1
        assert _consumed_count(g_ssh_other.grant_id) == 0

        # Spend 2nd SSH use and confirm replay of claimed call_operation_id is refused.
        op_ssh_2 = "tool_call:comb-ssh-2"
        with task_work("task-comb-1"):
            set_agent_ref(worker)
            try:
                assert decide_call(
                    worker, "open_execution_ssh_session", {"session_id": "s-ok-2"}, operation_id=op_ssh_2
                ).allowed
            finally:
                set_agent_ref(None)
        assert repo.get(g_ssh_worker.grant_id).uses_remaining == 0
        assert gate.check_broker_action(
            MANAGER,
            "execution_ssh",
            "open_execution_ssh_session",
            {"session_id": "s-ok-2"},
            {**worker_ctx, "call_operation_id": op_ssh_2},
        ).allowed
        replay_ssh = gate.check_broker_action(
            MANAGER,
            "execution_ssh",
            "open_execution_ssh_session",
            {"session_id": "s-ok-2"},
            {**worker_ctx, "call_operation_id": op_ssh_2},
        )
        assert not replay_ssh.allowed and replay_ssh.reason_code == REASON_ACCESS_DENIED
        assert repo.get(g_ssh_other.grant_id).uses_remaining == 1
    finally:
        cedar.close()
        access_runtime._runtime_access.cache_clear()
        forget_task_context_keys()
