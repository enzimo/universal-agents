from __future__ import annotations

import dataclasses
import json
import hashlib
import logging
import os
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
from aiohttp.test_utils import TestClient, TestServer

from secure_tool_broker import credential_catalog
from secure_tool_broker.credential_catalog_store import (
    CredentialOwnerScope,
    CredentialCatalogStore,
)
from secure_tool_broker.credential_state import credential_owner_context
from secure_tool_broker.credential_state_store import (
    read_credential_state,
    write_credential_state,
)
from secure_tool_broker.departed_person_credentials import delete_person_credentials
from secure_tool_broker.sealbox_runtime import (
    SealboxRuntimeConfig,
    ensure_managed_sealbox_material,
)
from secure_tool_broker.sealbox_tenants import sealbox_tenant_environment
from id_generation import new_id, new_id_suffix
from custom_messages.contracts.access_v2 import (
    CredentialInjectionV1,
    CredentialsFolderOutcome,
    InjectionPlacement,
    PersonCredentialDeletionV1,
    SignInService,
)
from secure_tool_broker.service import SecureToolBrokerService
from secure_tools.providers import ToolContext
from tests.broker_access_support import (
    BROKER_ROOT,
    account_link,
    gateway_headers,
    open_gate,
)
from tests.owned_processes import (
    record_started_processes,
    require_graceful_stop,
    stop_owned_process,
    stopped_at_exit,
)


pytestmark = [
    pytest.mark.integration,
    pytest.mark.live,
]


def _find_binary(env_name: str, names: tuple[str, ...]) -> Path | None:
    configured = os.getenv(env_name)
    if configured:
        path = Path(configured).expanduser()
        return path if path.exists() else None
    for candidate in (
        *(Path("/tmp/sealbox/target/debug") / name for name in names),
        *(Path("/tmp/sealbox/target/release") / name for name in names),
        *(Path.home() / "projects/sealbox/target/debug" / name for name in names),
        *(Path.home() / "projects/sealbox/target/release" / name for name in names),
    ):
        if candidate.exists():
            return candidate
    for name in names:
        found = shutil.which(name)
        if found:
            return Path(found)
    return None


def _free_port() -> int:
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = int(sock.getsockname()[1])
    sock.close()
    return port


#: sealbox-server's log filter for a test's server: tower_http's debug line for each request
#: carries the request's ``x-request-id``.
SEALBOX_TEST_LOG_FILTER = "info,tower_http=debug"


def _start_own_sealbox(
    server: Path, server_env: dict[str, str], port: int, token_file: Path, *, wait_seconds: float = 8
) -> subprocess.Popen[str] | None:
    """Start sealbox-server on ``port``; None when another program already listens there.

    The port is picked free and closed before the server binds it, so another program can
    take it in between. sealbox-server logs its address before it binds, so neither that
    line nor a connection to the port shows that this server listens, and neither does a
    200 answer alone: any HTTP server may answer one. The start is done when a request
    carrying a random ``x-request-id`` gets a 200 and this server's own log holds that id,
    so this process served it. Another program on the port fails that check, and this
    server then stops with "Failed to bind address". A sealbox-server that answers but
    does not log request ids under ``SEALBOX_TEST_LOG_FILTER`` can never pass the check;
    the error at the deadline says so rather than calling it unreachable.

    The server's output goes to a log file of its own beside ``token_file``, named in the
    errors: a pipe nobody reads would stall a server that logs every request once it filled.
    A server this start began is stopped however the wait ends (an error, Ctrl-C, the
    deadline), since no caller holds it yet.
    """

    import httpx

    log_file = token_file.parent / f"sealbox-server-{port}-{new_id_suffix()}.log"
    with log_file.open("w") as log:
        process = subprocess.Popen(
            [str(server)],
            env={**server_env, "LISTEN_ADDR": f"127.0.0.1:{port}", "RUST_LOG": SEALBOX_TEST_LOG_FILTER},
            stdout=log,
            stderr=subprocess.STDOUT,
            text=True,
        )
    try:
        token = token_file.read_text().strip()
        answered_without_id = False
        deadline = time.time() + wait_seconds
        while time.time() < deadline:
            if process.poll() is not None:
                if "Failed to bind address" in log_file.read_text(errors="replace"):
                    return None
                raise RuntimeError(
                    f"sealbox-server exited early with code {process.returncode}; its output is in {log_file}"
                )
            request_id = new_id("sealbox_check")
            try:
                answer = httpx.get(
                    f"http://127.0.0.1:{port}/v2/admin/tenants",
                    headers={"Authorization": f"Bearer {token}", "x-request-id": request_id},
                    timeout=0.5,
                )
            except httpx.HTTPError:
                time.sleep(0.1)
                continue
            if answer.status_code == 200:
                # The server logs the request before it answers, so the id is in its log by now.
                if request_id in log_file.read_text(errors="replace"):
                    return process
                # Either another program answered (this server stops once it fails to bind)
                # or this server does not log request ids; the deadline tells them apart.
                answered_without_id = True
            time.sleep(0.1)
        if answered_without_id:
            raise RuntimeError(
                f"a server on port {port} answered the check with 200, but this sealbox-server's log "
                "never named the check's x-request-id; the check needs a sealbox-server that logs "
                f"request ids with RUST_LOG={SEALBOX_TEST_LOG_FILTER}; its output is in {log_file}"
            )
        raise RuntimeError(f"sealbox-server did not become reachable; its output is in {log_file}")
    except BaseException:
        stop_owned_process(process, name=f"sealbox-server on port {port}", timeout=3)
        raise


def _run_cli(
    cli: Path, args: list[str], *, env: dict[str, str], input_text: str | None = None
) -> subprocess.CompletedProcess[str]:
    completed = subprocess.run(
        [str(cli), *args],
        input=input_text,
        text=True,
        capture_output=True,
        env=env,
        timeout=15,
        check=False,
    )
    if completed.returncode != 0:
        raise RuntimeError(
            f"sealbox-cli failed: {args}\nstdout={completed.stdout}\nstderr={completed.stderr}"
        )
    return completed


def _run_cli_raw(
    cli: Path,
    args: list[str],
    *,
    env: dict[str, str],
    input_text: str | None = None,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [str(cli), *args],
        input=input_text,
        text=True,
        capture_output=True,
        env=env,
        timeout=15,
        check=False,
    )


@pytest.fixture
def live_sealbox(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    cli = _find_binary("SEALBOX_CLI_PATH", ("sealbox-cli", "sealbox"))
    server = _find_binary("SEALBOX_SERVER_PATH", ("sealbox-server",))
    if cli is None or server is None:
        pytest.skip(
            "sealbox-cli and sealbox-server are required for live Sealbox tests"
        )

    token_file = tmp_path / "root_token"
    store_path = tmp_path / "sealbox.db"
    runtime = SealboxRuntimeConfig(
        enabled=True,
        manage_service=True,
        auto_initialize=True,
        bind_host="127.0.0.1",
        bind_port=_free_port(),
        service_url=None,
        store_path=store_path,
        root_token_file=token_file,
        tenant_material_dir=tmp_path / "tenants",
        api_version="v2",
        ready_timeout_seconds=8,
    )
    ensure_managed_sealbox_material(runtime)

    server_env = os.environ.copy()
    server_env.update(
        {
            "STORE_PATH": str(store_path),
            "AUTH_TOKEN_FILE": str(token_file),
        }
    )
    started: subprocess.Popen[str] | None = None
    for _attempt in range(3):
        started = _start_own_sealbox(server, server_env, runtime.bind_port, token_file)
        if started is not None:
            break
        runtime = dataclasses.replace(runtime, bind_port=_free_port())
    if started is None:
        raise RuntimeError("every port the test picked was taken before sealbox-server could listen on it")
    process = started
    port = runtime.bind_port
    try:
        root_env = os.environ.copy()
        root_env.update(
            {
                "SEALBOX_CLI_PATH": str(cli),
                "SEALBOX_URL": runtime.url,
                "SEALBOX_TOKEN_FILE": str(token_file),
                "SEALBOX_ROOT_TOKEN_FILE": str(token_file),
                "SEALBOX_API_VERSION": "v2",
                "SEALBOX_OUTPUT_FORMAT": "json",
                "SECURE_TOOL_BROKER_CREDENTIALS_DIR": str(
                    tmp_path / "broker_credentials"
                ),
                "SECURE_TOOL_BROKER_CREDENTIAL_CATALOG_DB_PATH": str(
                    tmp_path / "credential_catalog.db"
                ),
                "SECURE_TOOL_BROKER_SEALBOX_TENANT_MATERIAL_DIR": str(
                    runtime.tenant_material_dir
                ),
            }
        )
        for key, value in root_env.items():
            monkeypatch.setenv(key, value)

        def tenant_env(owner_id: str, *, provision: bool = True) -> dict[str, str]:
            result = sealbox_tenant_environment(
                scope_kind="user",
                owner_id=owner_id,
                provision=provision,
            )
            assert isinstance(result, dict), result
            return result

        def restart() -> None:
            nonlocal process
            require_graceful_stop(process, name=f"sealbox-server on port {port}", timeout=3)
            restarted = _start_own_sealbox(server, server_env, port, token_file)
            if restarted is None:
                pytest.fail(f"another program took port {port} while sealbox-server restarted")
            process = restarted

        yield {
            "cli": cli,
            "root_env": root_env,
            "tenant_env": tenant_env,
            "restart": restart,
            "process": process,
            "port": port,
            "server": server,
            "store_path": store_path,
        }
    except BaseException:
        # Only the setup's own error gets here, and it stays the one reported. pytest resumes
        # the fixture normally after a failing test, so a kill below is reported as a
        # teardown error beside the test's own failure.
        stop_owned_process(process, name=f"sealbox-server on port {port}", timeout=3)
        raise
    # restart() may have replaced the server, so this stops the one running now.
    require_graceful_stop(process, name=f"sealbox-server on port {port}", timeout=3)


async def _assert_unknown_form_result_after_broker_restart(tmp_path: Path, session_id: str) -> None:
    """A new broker loses the form session while its saved Sealbox credential remains."""

    from assistant_gateway.config import GatewayInstanceConfig
    from assistant_gateway.gateway import UserGateway
    from assistant_gateway.http_secure_broker import HttpGatewaySecureBroker
    from assistant_gateway.store import GatewayStateStore
    from custom_messages.contracts.credentials_v1 import SecureCredentialCollectionRequest
    from tests.protocol1_work_support import (
        attach_gateway_protocol1_work,
        decode_captured_credential_form_result,
    )

    config = GatewayInstanceConfig.create(
        instance_name="credential-restart-gateway",
        instance_root=str(tmp_path / "gateway_instance"),
        team_id="credential-restart-team",
        timezone="UTC",
        manager_agent_id="restart-manager",
    )
    config.user.canonical_user_id = "live-user-a"
    config.save()
    events: list = []
    gateway = UserGateway(
        config, output_sink=None, event_sink=events.append,
        state_store=GatewayStateStore(str(tmp_path / "gateway_state.db")),
    )
    gateway.state_store.create_session(
        session_key="credential-session", conversation_id="credential-conversation",
        manager_agent_id=config.manager.manager_agent_id,
        owner_canonical_user_id="live-user-a",
    )
    p1_gw = attach_gateway_protocol1_work(gateway, tmp_path=tmp_path)
    request = SecureCredentialCollectionRequest(
        service_name="Example", credential_key="example_signup", purpose="Store the signup details.",
        parent_task_id="credential-task",
    )
    restarted = SecureToolBrokerService(token=BROKER_ROOT, access_gate=open_gate())
    async with TestClient(TestServer(restarted.build_app())) as client:
        base = str(client.make_url("/")).rstrip("/")
        gateway._credential_workflow._broker = HttpGatewaySecureBroker(
            internal_base_url=base, public_base_url=base,
            token=gateway_headers()["Authorization"].removeprefix("Bearer "),
        )
        await gateway._credential_workflow.poll_session(
            status_url=f"{base}/v1/credential-collection/sessions/{session_id}",
            session_id=session_id, request_content=request, correlation_id="credential-correlation",
            conversation_id="credential-conversation", session_key="credential-session",
        )
    [closing] = [event for event in events if event.message_type == "secure_credential_result"]
    assert closing.correlation_id == request.credential_request_id
    assert closing.text == (
        "The secure form for `example_signup` could not be checked. "
        "The gateway cannot confirm whether anything was stored or changed."
    )
    frames = p1_gw.js.credential_form_results()
    assert len(frames) == 1
    result = decode_captured_credential_form_result(frames[-1])
    assert result.status == "credential_unavailable"
    assert result.error == "Credential collection result could not be confirmed."


@pytest.mark.asyncio
async def test_live_sealbox_credential_collection_form_and_catalog_resolution(
    live_sealbox,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SECURE_TOOL_BROKER_DEFAULT_CREDENTIAL_WRITE_SOURCE", "sealbox")
    monkeypatch.setenv("TEAM_INSTANCE_NAME", "live-sealbox")
    context = ToolContext(canonical_user_id="live-user-a", principal_type="user")
    service = SecureToolBrokerService(token=BROKER_ROOT, access_gate=open_gate())

    async with TestClient(TestServer(service.build_app())) as client:
        create = await client.post(
            "/v1/credential-collection/sessions",
            headers=gateway_headers(),
            json={
                "context": {
                    "canonical_user_id": "live-user-a",
                    "principal_type": "user",
                },
                "request": {
                    "credential_key": "example_signup",
                    "service_name": "Example",
                    "store_target": "sealbox",
                    "fields": [
                        {
                            "name": "username",
                            "kind": "username",
                            "visibility": "metadata_visible",
                            "value_source": "agent_supplied_metadata",
                            "value": "user@example.com",
                        },
                        {
                            "name": "service_password",
                            "kind": "password",
                            "visibility": "secret",
                            "value_source": "store_generated_secret",
                            "generation_policy": "store_native",
                        },
                    ],
                },
            },
        )
        create_payload = await create.json()
        form_path = create_payload["form_url"].split(
            str(client.make_url("/").origin()), 1
        )[-1]
        form = await client.get(form_path)
        form_text = await form.text()
        submit = await client.post(
            form_path, data={"field__username": "user@example.com"}
        )
        status = await client.get(
            f"/v1/credential-collection/sessions/{create_payload['session_id']}",
            headers=gateway_headers(),
        )
        status_payload = await status.json()

    assert create.status == 200
    assert form.status == 200
    assert "will be generated inside the credential store" in form_text
    assert "field__service_password" not in form_text
    assert submit.status == 200
    assert status_payload["status"] == "credential_stored"
    assert "generated_password" not in json.dumps(
        status_payload["result"], sort_keys=True
    )

    resolved = credential_catalog.resolve_secret_field(
        "example_signup", "service_password", context=context
    )
    assert not hasattr(resolved, "status")
    assert resolved.source == "sealbox"
    assert len(resolved.value) == 32
    assert resolved.value not in json.dumps(status_payload["result"], sort_keys=True)
    assert (
        resolved.value.encode("utf-8")
        not in (tmp_path / "credential_catalog.db").read_bytes()
    )

    await _assert_unknown_form_result_after_broker_restart(tmp_path, create_payload["session_id"])
    # Losing the broker session must not be mistaken for losing the saved secret.
    after_restart = credential_catalog.resolve_secret_field(
        "example_signup", "service_password", context=context
    )
    assert after_restart.value == resolved.value

    _run_cli(
        live_sealbox["cli"],
        [
            "credential",
            "set",
            "team-nats-agents:live-sealbox:example_signup",
            "--username",
            "user@example.com",
            "--output",
            "json",
        ],
        env=live_sealbox["tenant_env"]("live-user-a"),
        input_text="rotated-password",
    )
    delete_result = credential_catalog.delete_credential(
        {"credential_key": "example_signup"},
        context=context,
    )
    assert delete_result.status == "success"
    assert (
        "example_signup"
        not in credential_catalog.load_catalog(
            scope=CredentialOwnerScope.user("live-user-a")
        ).credentials
    )
    listed_after_delete = _run_cli(
        live_sealbox["cli"],
        [
            "credential",
            "list",
            "--key",
            "team-nats-agents:live-sealbox:example_signup",
            "--output",
            "json",
        ],
        env=live_sealbox["tenant_env"]("live-user-a"),
    )
    assert (
        "team-nats-agents:live-sealbox:example_signup" not in listed_after_delete.stdout
    )


def test_live_sealbox_secret_delete_without_version_removes_all_versions(
    live_sealbox,
) -> None:
    key = "live-all-version-delete"
    env = live_sealbox["tenant_env"]("live-delete-user")

    _run_cli(
        live_sealbox["cli"], ["secret", "set", key], env=env, input_text="value-v1"
    )
    _run_cli(
        live_sealbox["cli"], ["secret", "set", key], env=env, input_text="value-v2"
    )
    _run_cli(live_sealbox["cli"], ["secret", "get", key, "--version", "1"], env=env)
    _run_cli(live_sealbox["cli"], ["secret", "get", key, "--version", "2"], env=env)

    delete = _run_cli(live_sealbox["cli"], ["secret", "delete", key], env=env)

    assert "deleted successfully" in delete.stdout
    for args in (
        ["secret", "get", key],
        ["secret", "get", key, "--version", "1"],
        ["secret", "get", key, "--version", "2"],
    ):
        missing = _run_cli_raw(live_sealbox["cli"], args, env=env)
        assert missing.returncode != 0


def test_live_sealbox_credential_state_backend(
    live_sealbox, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(
        "SECURE_TOOL_BROKER_CREDENTIAL_STATE_BACKEND_MODE", "credential_source"
    )
    monkeypatch.setenv("SECURE_TOOL_BROKER_CREDENTIAL_STATE_BACKEND_SOURCE", "sealbox")
    monkeypatch.setenv(
        "SECURE_TOOL_BROKER_CREDENTIAL_STATE_BACKEND_NAMESPACE",
        "agent-credential-store",
    )

    with credential_owner_context("live-state-alice"):
        alice_result = write_credential_state("github.token", "ghp_alice_secret")
    with credential_owner_context("live-state-bob"):
        bob_result = write_credential_state("github.token", "ghp_bob_secret")
    with credential_owner_context("live-state-alice"):
        alice_resolved = read_credential_state("github.token")
    with credential_owner_context("live-state-bob"):
        bob_resolved = read_credential_state("github.token")

    assert alice_result.status == "success"
    assert bob_result.status == "success"
    assert (
        alice_result.content["credential_state_item_key"]
        == "agent-credential-store:github:token"
    )
    assert (
        bob_result.content["credential_state_item_key"]
        == "agent-credential-store:github:token"
    )
    assert alice_resolved == "ghp_alice_secret"
    assert bob_resolved == "ghp_bob_secret"


def test_live_agent_saves_cannot_register_or_rotate_a_persons_sealbox_sign_in(
    live_sealbox, monkeypatch: pytest.MonkeyPatch
) -> None:
    """C28: an agent cannot reach the person's stored sign-in record through register_existing_source
    and a later credential.collect rotation; both steps are refused and the sign-in is unchanged."""

    from secure_tool_broker.credential_expiry import (
        CREDENTIAL_RECORD_NAME_NOT_ALLOWED,
        CREDENTIAL_REPLACEMENT_FORM_ONLY,
    )
    from secure_tools.providers import ValidatedAction

    monkeypatch.setenv("SECURE_TOOL_BROKER_CREDENTIAL_STATE_BACKEND_MODE", "credential_source")
    monkeypatch.setenv("SECURE_TOOL_BROKER_CREDENTIAL_STATE_BACKEND_SOURCE", "sealbox")
    person = "live-c28-alice"
    stored = write_credential_state("github.token", "gho_person_sign_in_token", owner_id=person)
    assert stored.status == "success", stored
    sign_in_record = stored.content["credential_state_item_key"]
    context = ToolContext(
        agent_id="agent-1",
        named_agent_type="ResearchAgent",
        canonical_user_id=person,
        principal_type="user",
        team_id="live-c28-team",
        person_roles=("member",),
        work_id="ctx-1",
    )

    def act(action: str, params: dict) -> object:
        return credential_catalog.execute_credential_catalog_action(
            ValidatedAction(provider="credential_catalog", action=action, params=params), context
        )

    rotate_request = {"request": {
        "credential_key": "gh_alias", "display_name": "gh_alias", "purpose": "rotate", "store_target": "sealbox",
        "fields": [{"name": "token", "kind": "token", "visibility": "secret", "value_source": "store_generated_secret"}],
    }}
    registered = act(
        "credential.register_existing_source",
        {"credential_key": "gh_alias", "field_name": "token", "source": "sealbox",
         "item_id": sign_in_record, "field_ref": "value"},
    )
    assert registered.status == "error"
    assert registered.content["error_code"] == CREDENTIAL_RECORD_NAME_NOT_ALLOWED
    scope = CredentialOwnerScope.user(person)
    assert "gh_alias" not in credential_catalog.load_catalog(scope=scope).credentials

    # A row registered against the sign-in record before this rule cannot be rotated either.
    credential_catalog._save_catalog_credential(
        "gh_alias",
        credential_catalog.CatalogCredential(
            display_name="gh_alias",
            purpose="registered before Sealbox registration was refused",
            fields={"token": credential_catalog.CatalogCredentialField(
                kind="token", visibility="secret", value_source="existing_source",
                resolution_order=[credential_catalog.CatalogSourceRef(
                    source="sealbox", item_id=sign_in_record, item_name=sign_in_record, field_ref="value")],
            )},
        ),
        scope=scope,
    )
    rotated = act("credential.collect", rotate_request)
    assert rotated.status == "error"
    assert rotated.content["error_code"] == CREDENTIAL_REPLACEMENT_FORM_ONLY
    assert read_credential_state("github.token", owner_id=person) == "gho_person_sign_in_token"


def _model_key_state(monkeypatch):
    monkeypatch.setenv("SECURE_TOOL_BROKER_CREDENTIAL_STATE_BACKEND_MODE", "credential_source")
    monkeypatch.setenv("SECURE_TOOL_BROKER_CREDENTIAL_STATE_BACKEND_SOURCE", "sealbox")
    monkeypatch.setenv("SECURE_TOOL_BROKER_CREDENTIAL_STATE_BACKEND_FALLBACK_TO_FILES", "false")
    from secure_tool_broker.model_key_page import person_model_key_store, team_model_key_store

    team_model_key_store.cache_clear()
    person_model_key_store.cache_clear()


def _model_key_entry(value):
    from datetime import datetime, timezone
    from model_providers.endpoints import EndpointKind
    from secure_tool_broker.model_keys import StoredModelKey

    return StoredModelKey(
        address="https://model.example", kind=EndpointKind.OPENAI_COMPATIBLE,
        key=value, saved_at=datetime.now(timezone.utc), saved_by_person_id="owner-1",
        tested_model_id="test-model",
    )


@pytest.mark.parametrize("scope", ["team", "user"])
def test_live_first_model_key_save_provisions_only_on_write(live_sealbox, monkeypatch, scope, caplog):
    from secure_tool_broker.model_keys import ModelKeyStore

    _model_key_state(monkeypatch)
    caplog.set_level(logging.INFO)
    catalog = CredentialCatalogStore(live_sealbox["root_env"]["SECURE_TOOL_BROKER_CREDENTIAL_CATALOG_DB_PATH"])
    owner = CredentialOwnerScope(scope_kind=scope, owner_id="fresh-model-owner")
    store = ModelKeyStore(owner.owner_id, scope=scope)
    assert store.entries() == ()
    assert catalog.get_sealbox_tenant_mapping(owner) is None

    entry = _model_key_entry("first-model-save-canary")
    store.save(entry)
    assert catalog.get_sealbox_tenant_mapping(owner) is not None
    assert ModelKeyStore(owner.owner_id, scope=scope).get(entry.address) == entry
    assert entry.key not in caplog.text


@pytest.mark.asyncio
async def test_live_onboarding_model_key_handover_signed_lookup_and_restart(live_sealbox, tmp_path, monkeypatch, caplog):
    import asyncio
    from access_control.person_settings import PersonSettings
    from assistant_gateway.http_secure_broker import HttpGatewaySecureBroker
    from assistant_gateway.onboarding_account_keys import OnboardingAccountKeyHandover, read_handover, write_handover
    from custom_agents.model_keys import HttpModelKeyBroker
    from custom_messages.contracts.access_v2 import OnboardingModelKeyV1
    from runtime_settings.instance_layout import InstanceLayout
    from secure_tool_broker.model_key_page import person_model_key_store
    from tests.broker_access_support import TEST_TEAM, agent_context, caller_token
    from tests.broker_web_support import build_gate, start_broker

    _model_key_state(monkeypatch)
    caplog.set_level(logging.INFO)
    root = tmp_path / "instance"
    InstanceLayout.at(root).ensure_directories()
    entry = _model_key_entry("onboarding-sealbox-model-canary")
    path = write_handover(
        root, team_id=TEST_TEAM, person_id="owner-1", keys={},
        model_keys=[OnboardingModelKeyV1(address=entry.address, kind=entry.kind, model_id=entry.tested_model_id, value=entry.key)],
    )
    assert path is not None and path.exists()
    running, stop = await asyncio.to_thread(start_broker, build_gate(tmp_path), monkeypatch)
    try:
        # Before onboarding writes anything, a signed fresh-owner lookup is missing,
        # never HTTP 503, and must not provision either owner's tenant.
        fresh_reply = HttpModelKeyBroker().lookup(entry.address, agent_context("bob"))
        assert fresh_reply.state == "missing"
        notices = []
        handover = OnboardingAccountKeyHandover(
            instance_root=root, team_id=TEST_TEAM,
            broker=HttpGatewaySecureBroker(internal_base_url=running.base_url, public_base_url=running.base_url, token=caller_token("gateway")),
            roles_of=lambda person: ("owner",) if person == "owner-1" else None,
            send_notice=notices.append, retry_delays=(0.0,),
            # The gateway and the broker open the same access store (sharing choices).
            store=lambda: running.gate.links, catalog=lambda: running.gate.catalog,
        )
        await handover.run(asyncio.Event())
        assert read_handover(root) is None and not path.exists()
        assert notices
        client = HttpModelKeyBroker()
        reply = client.lookup(entry.address, agent_context("bob"))
        assert reply.key == entry.key and reply.owner == "team"
        catalog = CredentialCatalogStore(live_sealbox["root_env"]["SECURE_TOOL_BROKER_CREDENTIAL_CATALOG_DB_PATH"])
        assert catalog.get_sealbox_tenant_mapping(CredentialOwnerScope.user("bob")) is None

        personal = _model_key_entry("alice-personal-model-canary")
        person_model_key_store("alice").save(personal)
        assert client.lookup(entry.address, agent_context("alice")).key == personal.key
        assert client.lookup(entry.address, agent_context("bob")).key == entry.key
        forged = agent_context("bob")
        forged["canonical_user_id"] = "alice"
        with pytest.raises(RuntimeError, match="HTTP 403"):
            client.lookup(entry.address, forged)
        PersonSettings(running.gate.links, TEST_TEAM).set_team_keys("bob", False, by="owner-1")
        refused = client.lookup(entry.address, agent_context("bob"))
        assert not refused.team_keys_allowed and not refused.key
        PersonSettings(running.gate.links, TEST_TEAM).set_team_keys("bob", True, by="owner-1")
    finally:
        stop()

    live_sealbox["restart"]()
    _model_key_state(monkeypatch)
    running, stop = await asyncio.to_thread(start_broker, build_gate(tmp_path), monkeypatch)
    try:
        client = HttpModelKeyBroker()
        assert client.lookup(entry.address, agent_context("bob")).key == entry.key
        assert client.lookup(entry.address, agent_context("alice")).key == personal.key
        assert not path.exists()
    finally:
        stop()
    assert entry.key not in caplog.text and personal.key not in caplog.text


@pytest.mark.parametrize(("filename", "damage"), [
    ("token", "missing"), ("public.pem", "missing"), ("private.pem", "missing"),
    ("token", "corrupt"), ("public.pem", "corrupt"), ("private.pem", "corrupt"),
    ("public.pem", "mismatched"), ("private.pem", "mismatched"),
])
def test_live_damaged_tenant_blocks_model_key_reads_and_writes(live_sealbox, monkeypatch, filename, damage, caplog):
    from secure_tool_broker.model_keys import ModelKeyStore, ModelKeyStoreError

    _model_key_state(monkeypatch)
    caplog.set_level(logging.INFO)
    entry = _model_key_entry("damaged-tenant-model-canary")
    store = ModelKeyStore("damaged-owner", scope="user")
    store.save(entry)
    catalog = CredentialCatalogStore(live_sealbox["root_env"]["SECURE_TOOL_BROKER_CREDENTIAL_CATALOG_DB_PATH"])
    owner = CredentialOwnerScope.user("damaged-owner")
    mapping = catalog.get_sealbox_tenant_mapping(owner)
    directory = Path(live_sealbox["root_env"]["SECURE_TOOL_BROKER_SEALBOX_TENANT_MATERIAL_DIR"]) / mapping.material_id
    path = directory / filename
    if damage == "missing":
        path.unlink()
    elif damage == "mismatched":
        from secure_tool_broker.sealbox_runtime import ensure_sealbox_key_pair_files

        other = directory.parent / "other-pair"
        ensure_sealbox_key_pair_files(public_key_file=other / "public.pem", private_key_file=other / "private.pem")
        path.write_bytes((other / filename).read_bytes())
    else:
        path.write_text("invalid-tenant-material", encoding="utf-8")
    material = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in directory.iterdir() if p.is_file()}
    fresh = ModelKeyStore(owner.owner_id, scope="user")
    with pytest.raises(ModelKeyStoreError):
        fresh.get(entry.address)
    with pytest.raises(ModelKeyStoreError):
        fresh.save(entry.model_copy(update={"key": "replacement-must-not-be-saved"}))
    with credential_owner_context(owner.owner_id):
        assert write_credential_state("model.endpoint_keys_json", "{}").status == "error"
    assert catalog.get_sealbox_tenant_mapping(owner) == mapping
    assert {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in directory.iterdir() if p.is_file()} == material
    assert entry.key not in caplog.text and "replacement-must-not-be-saved" not in caplog.text


def test_live_removal_deletes_the_persons_sealbox_sign_ins_only(
    live_sealbox, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Removing a person deletes their sign-ins from their Sealbox tenant; others' stay."""

    monkeypatch.setenv(
        "SECURE_TOOL_BROKER_CREDENTIAL_STATE_BACKEND_MODE", "credential_source"
    )
    monkeypatch.setenv("SECURE_TOOL_BROKER_CREDENTIAL_STATE_BACKEND_SOURCE", "sealbox")
    for person in ("live-departing", "live-staying"):
        for key in ("github.token", "gog.token_json", "x.sign_in_json"):
            stored = write_credential_state(key, f"{person}-{key}", owner_id=person)
            assert stored.status == "success", stored
    with credential_owner_context("live-team", scope_kind="team"):
        assert write_credential_state("x.oauth_client_json", "team-x-app").status == "success"
    request = PersonCredentialDeletionV1(team_id="live-team", person_id="live-departing")

    removed = delete_person_credentials(request)
    repeated = delete_person_credentials(request)
    never_signed_in = delete_person_credentials(
        request.model_copy(update={"person_id": "live-never-signed-in"})
    )

    assert removed.sign_ins_deleted == (SignInService.GITHUB, SignInService.GOOGLE, SignInService.X)
    # Sealbox holds the values, so this person never had a credentials folder.
    assert removed.sign_ins_failed == () and removed.folder is CredentialsFolderOutcome.ABSENT
    assert repeated.sign_ins_deleted == () and repeated.sign_ins_failed == ()
    assert never_signed_in.sign_ins_deleted == () and never_signed_in.sign_ins_failed == ()
    for key in ("github.token", "gog.token_json", "x.sign_in_json"):
        assert read_credential_state(key, owner_id="live-departing") is None
        assert read_credential_state(key, owner_id="live-staying") == f"live-staying-{key}"
    with credential_owner_context("live-team", scope_kind="team"):
        assert read_credential_state("x.oauth_client_json") == "team-x-app"


@pytest.mark.asyncio
async def test_live_two_users_same_key_api_hydration_restart_and_revocation(
    live_sealbox,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SECURE_TOOL_BROKER_DEFAULT_CREDENTIAL_WRITE_SOURCE", "sealbox")
    monkeypatch.setenv("SECURE_TOOL_BROKER_SECRET_CACHE_TTL_SECONDS", "0")
    monkeypatch.setenv("TEAM_INSTANCE_NAME", "live-multi-user")
    service = SecureToolBrokerService(token=BROKER_ROOT, access_gate=open_gate())

    request_template = {
        "credential_key": "shared_logical_key",
        "service_name": "Live Echo",
        "store_target": "sealbox",
        "fields": [
            {
                "name": "api_key",
                "kind": "api_key",
                "visibility": "secret",
                "value_source": "user_input",
            }
        ],
    }

    async def collect_for_user(client: TestClient, owner_id: str, value: str) -> None:
        create = await client.post(
            "/v1/credential-collection/sessions",
            headers=gateway_headers(),
            json={
                "context": {
                    "canonical_user_id": owner_id,
                    "principal_type": "user",
                },
                "request": request_template,
            },
        )
        assert create.status == 200, await create.text()
        payload = await create.json()
        form_path = payload["form_url"].split(str(client.make_url("/").origin()), 1)[-1]
        submit = await client.post(
            form_path,
            data={
                "field__api_key": value,
                "canonical_user_id": "attacker-selected-owner",
                "owner_id": "attacker-selected-owner",
            },
        )
        assert submit.status == 200, await submit.text()
        status = await client.get(
            f"/v1/credential-collection/sessions/{payload['session_id']}",
            headers=gateway_headers(),
        )
        assert (await status.json())["status"] == "credential_stored"

    async with TestClient(TestServer(service.build_app())) as client:
        await collect_for_user(client, "user-alice", "alice-live-secret")
        await collect_for_user(client, "user-bob", "bob-live-secret")

    # Each person's own account link says where their credential goes; the
    # broker's gate chooses it, so a request cannot pick another person's.
    live_key = (
        CredentialInjectionV1(
            placement=InjectionPlacement.HEADER, name="X-Live-Key", field="api_key"
        ),
    )

    def person_context(owner_id: str) -> ToolContext:
        return ToolContext(
            canonical_user_id=owner_id,
            principal_type="user",
            account_link=account_link(
                "http:live-echo",
                "shared_logical_key",
                owner_id=owner_id,
                injections=live_key,
            ),
        )

    alice_context = person_context("user-alice")
    bob_context = person_context("user-bob")
    missing_context = ToolContext(
        canonical_user_id="user-charlie", principal_type="user"
    )
    alice = credential_catalog.resolve_secret_field(
        "shared_logical_key", "api_key", context=alice_context
    )
    bob = credential_catalog.resolve_secret_field(
        "shared_logical_key", "api_key", context=bob_context
    )
    missing = credential_catalog.resolve_secret_field(
        "shared_logical_key", "api_key", context=missing_context
    )
    assert alice.value == "alice-live-secret"
    assert bob.value == "bob-live-secret"
    assert getattr(missing, "status", None) == "error"

    received: list[str] = []

    class EchoHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            received.append(self.headers.get("X-Live-Key", ""))
            body = b'{"ok":true}'
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, _format: str, *_args: object) -> None:
            return

    echo = ThreadingHTTPServer(("127.0.0.1", 0), EchoHandler)
    thread = threading.Thread(target=echo.serve_forever, daemon=True)
    thread.start()
    try:
        url = f"http://127.0.0.1:{echo.server_address[1]}/check"
        for context, attempted_owner in (
            (alice_context, "user-bob"),
            (bob_context, "user-alice"),
        ):
            result = credential_catalog.api_request(
                {"owner_id": attempted_owner, "method": "GET", "url": url},
                context=context,
            )
            assert result.status == "success", result
        placeholder = credential_catalog.api_request(
            {"method": "GET", "url": url, "headers": {"X-Live-Key": "${LIVE_API_KEY}"}},
            context=alice_context,
        )
        assert placeholder.content["error_code"] == "api_request_placeholders_unsupported"
    finally:
        echo.shutdown()
        echo.server_close()
        thread.join(timeout=3)
    assert received == ["alice-live-secret", "bob-live-secret"]

    store = CredentialCatalogStore(tmp_path / "credential_catalog.db")
    alice_mapping = store.get_sealbox_tenant_mapping(
        CredentialOwnerScope.user("user-alice")
    )
    bob_mapping = store.get_sealbox_tenant_mapping(
        CredentialOwnerScope.user("user-bob")
    )
    assert alice_mapping is not None
    assert bob_mapping is not None
    assert alice_mapping.tenant_id != bob_mapping.tenant_id
    assert alice_mapping.material_id != bob_mapping.material_id

    live_sealbox["restart"]()
    bob_after_restart = credential_catalog.resolve_secret_field(
        "shared_logical_key", "api_key", context=bob_context
    )
    assert bob_after_restart.value == "bob-live-secret"

    deleted = credential_catalog.delete_credential(
        {"credential_key": "shared_logical_key"},
        context=alice_context,
    )
    assert deleted.status == "success"
    bob_after_alice_delete = credential_catalog.resolve_secret_field(
        "shared_logical_key", "api_key", context=bob_context
    )
    assert bob_after_alice_delete.value == "bob-live-secret"

    listed = _run_cli(
        live_sealbox["cli"],
        ["tenant", "token", "list", bob_mapping.tenant_id, "--output", "json"],
        env=live_sealbox["root_env"],
    )
    token_payload = json.loads(listed.stdout)
    token_id = token_payload["tokens"][0]["id"]
    _run_cli(
        live_sealbox["cli"],
        [
            "tenant",
            "token",
            "revoke",
            bob_mapping.tenant_id,
            token_id,
            "--output",
            "json",
        ],
        env=live_sealbox["root_env"],
    )
    revoked = credential_catalog.resolve_secret_field(
        "shared_logical_key", "api_key", context=bob_context
    )
    assert getattr(revoked, "status", None) == "error"


@pytest.mark.asyncio
async def test_live_team_tenants_are_isolated_restartable_and_revocable(
    live_sealbox,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SECURE_TOOL_BROKER_DEFAULT_CREDENTIAL_WRITE_SOURCE", "sealbox")
    monkeypatch.setenv("SECURE_TOOL_BROKER_SECRET_CACHE_TTL_SECONDS", "0")
    monkeypatch.setenv("TEAM_INSTANCE_NAME", "live-team-scope")
    service = SecureToolBrokerService(token=BROKER_ROOT, access_gate=open_gate())

    async def collect_for_team(
        client: TestClient,
        *,
        user_id: str,
        team_id: str,
        value: str,
    ) -> None:
        create = await client.post(
            "/v1/credential-collection/sessions",
            headers=gateway_headers(),
            json={
                "context": {
                    "canonical_user_id": user_id,
                    "team_id": team_id,
                    "principal_type": "user",
                    "person_roles": ["admin"],
                },
                "request": {
                    "credential_key": "shared_team_key",
                    "service_name": "Live Team MCP",
                    "store_target": "sealbox",
                    "owner_scope_kind": "team",
                    "fields": [
                        {
                            "name": "access_token",
                            "kind": "token",
                            "visibility": "secret",
                            "value_source": "user_input",
                        }
                    ],
                },
            },
        )
        assert create.status == 200, await create.text()
        payload = await create.json()
        form_path = payload["form_url"].split(str(client.make_url("/").origin()), 1)[-1]
        submitted = await client.post(
            form_path,
            data={
                "field__access_token": value,
                "team_id": "attacker-selected-team",
                "owner_id": "attacker-selected-team",
            },
        )
        assert submitted.status == 200, await submitted.text()

    async with TestClient(TestServer(service.build_app())) as client:
        await collect_for_team(
            client,
            user_id="team-a-admin",
            team_id="team-a",
            value="team-a-live-secret",
        )
        await collect_for_team(
            client,
            user_id="team-b-admin",
            team_id="team-b",
            value="team-b-live-secret",
        )

    team_a_scope = CredentialOwnerScope.team("team-a")
    team_b_scope = CredentialOwnerScope.team("team-b")
    team_a = credential_catalog.resolve_secret_field(
        "shared_team_key", "access_token", scope=team_a_scope
    )
    team_b = credential_catalog.resolve_secret_field(
        "shared_team_key", "access_token", scope=team_b_scope
    )
    user_view = credential_catalog.resolve_secret_field(
        "shared_team_key",
        "access_token",
        scope=CredentialOwnerScope.user("team-a-admin"),
    )
    assert team_a.value == "team-a-live-secret"
    assert team_b.value == "team-b-live-secret"
    assert getattr(user_view, "status", None) == "error"

    store = CredentialCatalogStore(tmp_path / "credential_catalog.db")
    team_a_mapping = store.get_sealbox_tenant_mapping(team_a_scope)
    team_b_mapping = store.get_sealbox_tenant_mapping(team_b_scope)
    assert team_a_mapping is not None
    assert team_b_mapping is not None
    assert team_a_mapping.tenant_id != team_b_mapping.tenant_id
    assert team_a_mapping.material_id != team_b_mapping.material_id

    live_sealbox["restart"]()
    after_restart = credential_catalog.resolve_secret_field(
        "shared_team_key", "access_token", scope=team_b_scope
    )
    assert after_restart.value == "team-b-live-secret"

    deleted = credential_catalog.delete_credential(
        {"credential_key": "shared_team_key"},
        scope=team_a_scope,
    )
    assert deleted.status == "success"
    team_b_after_delete = credential_catalog.resolve_secret_field(
        "shared_team_key", "access_token", scope=team_b_scope
    )
    assert team_b_after_delete.value == "team-b-live-secret"

    listed = _run_cli(
        live_sealbox["cli"],
        ["tenant", "token", "list", team_b_mapping.tenant_id, "--output", "json"],
        env=live_sealbox["root_env"],
    )
    token_id = json.loads(listed.stdout)["tokens"][0]["id"]
    _run_cli(
        live_sealbox["cli"],
        [
            "tenant",
            "token",
            "revoke",
            team_b_mapping.tenant_id,
            token_id,
            "--output",
            "json",
        ],
        env=live_sealbox["root_env"],
    )
    revoked = credential_catalog.resolve_secret_field(
        "shared_team_key", "access_token", scope=team_b_scope
    )
    assert getattr(revoked, "status", None) == "error"


def test_live_team_transfer_carries_an_api_key_kept_in_sealbox(
    live_sealbox, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog
) -> None:
    """The transfer reads a catalog API key from real Sealbox and stores it again for the new instance."""

    from secure_tool_broker.credential_transfer import export_credentials, import_credentials

    team_id = "team-transfer-live"
    secret_value = "live-team-api-key-kept-in-sealbox"
    scope = CredentialOwnerScope.team(team_id)
    monkeypatch.setenv("TEAM_INSTANCE_NAME", "transfer-live")
    monkeypatch.setenv(
        "SECURE_TOOL_BROKER_CREDENTIAL_TEMPLATE_OVERRIDES_PATH", str(tmp_path / "template_overrides.yaml")
    )
    saved = credential_catalog.collect_credential(
        {
            "credential_key": "search_api",
            "display_name": "Search API",
            "store_target": "sealbox",
            "fields": [{"name": "api_key", "kind": "api_key", "visibility": "secret", "value_source": "user_input"}],
        },
        {"api_key": secret_value},
        scope=scope,
    )
    assert saved.status == "success", saved.error

    records = export_credentials(team_id, [])
    [entry] = [record for record in records if record["kind"] == "catalog_entry"]
    assert entry["secret_values"] == {"api_key": secret_value}

    # The new instance has its own catalog; the value is stored again through it.
    monkeypatch.setenv("SECURE_TOOL_BROKER_CREDENTIAL_CATALOG_DB_PATH", str(tmp_path / "new_credential_catalog.db"))
    credential_catalog._SECRET_CACHE.clear()
    [outcome] = import_credentials([entry], team_id=team_id)
    assert outcome.imported, outcome.reason
    resolved = credential_catalog.resolve_secret_field("search_api", "api_key", scope=scope)
    assert isinstance(resolved, credential_catalog.ResolvedCredentialField), resolved
    assert (resolved.value, resolved.source) == (secret_value, "sealbox")
    assert secret_value not in caplog.text


def test_live_team_transfer_keeps_colliding_names_and_existing_secrets_separate(
    live_sealbox, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog
) -> None:
    """New catalog references must not overwrite another field or an existing destination secret."""

    from secure_tool_broker.credential_transfer import export_credentials, import_credentials

    team_id = "team-transfer-collisions-live"
    scope = CredentialOwnerScope.team(team_id)
    monkeypatch.setenv("TEAM_INSTANCE_NAME", "transfer-collisions-live")
    monkeypatch.setenv(
        "SECURE_TOOL_BROKER_CREDENTIAL_TEMPLATE_OVERRIDES_PATH", str(tmp_path / "template_overrides.yaml")
    )
    expected = {".api_key": "live-imported-first-secret", "api_key": "live-imported-second-secret"}
    saved = credential_catalog.collect_credential(
        {
            "credential_key": ".search_api",
            "display_name": "Imported API",
            "fields": [
                {"name": name, "kind": "api_key", "field_ref": f"source-field-{index}"}
                for index, name in enumerate(expected)
            ],
        },
        expected,
        scope=scope,
    )
    assert saved.status == "success", saved.error
    records = export_credentials(team_id, [])

    # The same real server gives the new catalog its own tenant and secret storage.
    monkeypatch.setenv("SECURE_TOOL_BROKER_CREDENTIAL_CATALOG_DB_PATH", str(tmp_path / "destination_catalog.db"))
    monkeypatch.setenv("SECURE_TOOL_BROKER_SEALBOX_TENANT_MATERIAL_DIR", str(tmp_path / "destination_tenants"))
    credential_catalog._SECRET_CACHE.clear()
    existing_value = "live-existing-destination-secret"
    saved = credential_catalog.collect_credential(
        {
            "credential_key": "search_api",
            "display_name": "Existing API",
            "fields": [{"name": "api_key", "kind": "api_key"}],
        },
        {"api_key": existing_value},
        scope=scope,
    )
    assert saved.status == "success", saved.error

    [outcome] = import_credentials(records, team_id=team_id)
    assert outcome.imported, outcome.reason
    for name, value in expected.items():
        resolved = credential_catalog.resolve_secret_field(".search_api", name, scope=scope)
        assert isinstance(resolved, credential_catalog.ResolvedCredentialField)
        assert (resolved.value, resolved.source) == (value, "sealbox")
    existing = credential_catalog.resolve_secret_field("search_api", "api_key", scope=scope)
    assert isinstance(existing, credential_catalog.ResolvedCredentialField)
    assert existing.value == existing_value
    [repeated] = import_credentials(records, team_id=team_id)
    assert not repeated.imported and "kept the current credential" in repeated.reason
    for value in [*expected.values(), existing_value]:
        assert value not in caplog.text


def test_live_team_transfer_reuses_secrets_after_catalog_storage_failure(
    live_sealbox, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog
) -> None:
    """A refused catalog save can retry against the same real Sealbox item and publish a complete entry."""
    from secure_tool_broker.credential_transfer import export_credentials, import_credentials

    team_id = "team-transfer-retry-live"
    scope = CredentialOwnerScope.team(team_id)
    monkeypatch.setenv("TEAM_INSTANCE_NAME", "transfer-retry-live")
    monkeypatch.setenv(
        "SECURE_TOOL_BROKER_CREDENTIAL_TEMPLATE_OVERRIDES_PATH", str(tmp_path / "template_overrides.yaml")
    )
    secret_value = "live-retried-catalog-secret"
    saved = credential_catalog.collect_credential(
        {"credential_key": "search_api", "display_name": "Search account",
         "fields": [{"name": "api_key", "kind": "api_key"}, {"name": "username", "kind": "username"}]},
        {"api_key": secret_value, "username": "account-owner"}, scope=scope,
    )
    assert saved.status == "success", saved.error
    records = export_credentials(team_id, [])
    monkeypatch.setenv("SECURE_TOOL_BROKER_CREDENTIAL_CATALOG_DB_PATH", str(tmp_path / "retry_catalog.db"))
    monkeypatch.setenv("SECURE_TOOL_BROKER_SEALBOX_TENANT_MATERIAL_DIR", str(tmp_path / "retry_tenants"))
    credential_catalog._SECRET_CACHE.clear()
    original_put = CredentialCatalogStore.put_credential
    original_run = credential_catalog.run_sealbox
    attempted_rows = []
    written_items = []

    def fail_first_put(self, owner_scope, key, credential, **kwargs):
        attempted_rows.append(credential)
        if len(attempted_rows) == 1:
            raise RuntimeError("catalog storage unavailable")
        return original_put(self, owner_scope, key, credential, **kwargs)

    def record_secret_writes(args, **kwargs):
        if list(args[:2]) == ["secret", "set"]:
            written_items.append(args[2])
        return original_run(args, **kwargs)

    monkeypatch.setattr(CredentialCatalogStore, "put_credential", fail_first_put)
    monkeypatch.setattr(credential_catalog, "run_sealbox", record_secret_writes)
    [failed] = import_credentials(records, team_id=team_id)
    assert not failed.imported
    assert "search_api" not in credential_catalog.load_catalog(scope=scope).credentials
    [retried] = import_credentials(records, team_id=team_id)
    assert retried.imported, retried.reason
    assert len(written_items) == 2 and written_items[0] == written_items[1]
    assert len(attempted_rows) == 2
    assert all(set(row["fields"]) == {"api_key", "username"} for row in attempted_rows)
    restored = credential_catalog.load_catalog(scope=scope).credentials["search_api"]
    assert restored.fields["username"].value == "account-owner"
    resolved = credential_catalog.resolve_secret_field("search_api", "api_key", scope=scope)
    assert isinstance(resolved, credential_catalog.ResolvedCredentialField)
    assert (resolved.value, resolved.source) == (secret_value, "sealbox")
    assert resolved.source_ref["item_id"] == written_items[0]
    assert "event=credentials_transfer_catalog_import_failed" in caplog.text
    assert secret_value not in caplog.text


def test_a_sealbox_start_does_not_take_another_tests_server_on_its_port_for_its_own(tmp_path: Path) -> None:
    server = _find_binary("SEALBOX_SERVER_PATH", ("sealbox-server",))
    if server is None:
        pytest.skip("sealbox-server is required for live Sealbox tests")
    for name in ("other", "own"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "root_token").write_text(f"{name}-root-token-{os.getpid()}\n")
    other_env = {**os.environ, "STORE_PATH": str(tmp_path / "other" / "sealbox.db"),
                 "AUTH_TOKEN_FILE": str(tmp_path / "other" / "root_token")}
    port = _free_port()
    other = _start_own_sealbox(server, other_env, port, tmp_path / "other" / "root_token")
    assert other is not None
    with stopped_at_exit(other, name="the other test's sealbox-server", timeout=3):
        own_env = {**os.environ, "STORE_PATH": str(tmp_path / "own" / "sealbox.db"),
                   "AUTH_TOKEN_FILE": str(tmp_path / "own" / "root_token")}

        # The other test's server answers on the port but refuses this test's token.
        assert _start_own_sealbox(server, own_env, port, tmp_path / "own" / "root_token") is None
        assert other.poll() is None


def test_a_sealbox_start_does_not_take_a_server_that_answers_every_request_for_its_own(tmp_path: Path) -> None:
    server = _find_binary("SEALBOX_SERVER_PATH", ("sealbox-server",))
    if server is None:
        pytest.skip("sealbox-server is required for live Sealbox tests")
    token_file = tmp_path / "root_token"
    token_file.write_text(f"own-root-token-{os.getpid()}\n")
    answered: list[str] = []

    class AnswerEverything(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            answered.append(self.path)
            self.send_response(200)
            self.send_header("Content-Length", "0")
            self.end_headers()

        def log_message(self, _format: str, *_args: object) -> None:
            return

    catch_all = ThreadingHTTPServer(("127.0.0.1", 0), AnswerEverything)
    threading.Thread(target=catch_all.serve_forever, daemon=True).start()
    try:
        env = {**os.environ, "STORE_PATH": str(tmp_path / "sealbox.db"), "AUTH_TOKEN_FILE": str(token_file)}
        with record_started_processes() as started:
            assert _start_own_sealbox(server, env, catch_all.server_address[1], token_file) is None
            [own] = started
            assert own.poll() is not None  # it stopped on its own, failing to bind
    finally:
        catch_all.shutdown()
        catch_all.server_close()
    assert answered  # the program on the port did answer the check with 200


def test_a_sealbox_start_names_a_server_that_answers_without_logging_the_checks_request_id(
    tmp_path: Path,
) -> None:
    # A stand-in for a sealbox-server that binds its port and answers every check with 200
    # but logs nothing, as one that does not log request ids would.
    program = tmp_path / "answer_without_logging.py"
    program.write_text(
        "import os\n"
        "from http.server import BaseHTTPRequestHandler, HTTPServer\n"
        "\n"
        "class AnswerEverything(BaseHTTPRequestHandler):\n"
        "    def do_GET(self):\n"
        "        self.send_response(200)\n"
        "        self.send_header('Content-Length', '0')\n"
        "        self.end_headers()\n"
        "\n"
        "    def log_message(self, *_args):\n"
        "        pass\n"
        "\n"
        "host, port = os.environ['LISTEN_ADDR'].rsplit(':', 1)\n"
        "HTTPServer((host, int(port)), AnswerEverything).serve_forever()\n"
    )
    stand_in = tmp_path / "sealbox-server"
    stand_in.write_text(f"#!/bin/sh\nexec {shlex.quote(sys.executable)} -I {shlex.quote(str(program))}\n")
    stand_in.chmod(0o755)
    token_file = tmp_path / "root_token"
    token_file.write_text("root-token\n")

    with record_started_processes() as started:
        with pytest.raises(RuntimeError) as raised:
            _start_own_sealbox(stand_in, dict(os.environ), _free_port(), token_file, wait_seconds=2)
        [server] = started
        assert server.returncode == -signal.SIGTERM  # it still ran at the deadline; the start stopped it
    message = str(raised.value)
    assert "answered the check with 200, but this sealbox-server's log never named the check's x-request-id" in message
    assert f"RUST_LOG={SEALBOX_TEST_LOG_FILTER}" in message
    assert "did not become reachable" not in message


def test_a_sealbox_server_the_start_began_is_stopped_when_the_wait_for_it_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import httpx

    stand_in = tmp_path / "sealbox-server"
    stand_in.write_text("#!/bin/sh\nexec sleep 60\n")
    stand_in.chmod(0o755)
    token_file = tmp_path / "root_token"
    token_file.write_text("root-token\n")

    def failing_check(*_args: object, **_kwargs: object) -> None:
        raise RuntimeError("the readiness check failed")

    monkeypatch.setattr(httpx, "get", failing_check)
    with record_started_processes() as started:
        with pytest.raises(RuntimeError, match="the readiness check failed"):
            _start_own_sealbox(stand_in, dict(os.environ), _free_port(), token_file)
        [server] = started
        assert server.returncode == -signal.SIGTERM


def test_live_sealbox_temporary_credential_expiry_overwrite_fallback_and_janitor(
    live_sealbox,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A6 + Lead Intervention 0005: real Sealbox TTL over an existing key, immediate refusal, janitor cleanup + link revocation + notice."""

    from datetime import datetime, timedelta, timezone
    from types import SimpleNamespace
    from access_catalog.catalog import CatalogSource
    from access_control.account_sharing import TeamAccountSharing
    from access_control.entities import AGENT_ROLE_SYSTEM, role_id
    from custom_messages.contracts.access_v2 import (
        AccessLevel,
        AccessNoticeKind,
        AccountLinkStatus,
        AccountLinkV1,
        AccountMode,
        AccountSharing,
        ClassificationSource,
        LinkOwnerKind,
        LinkPurpose,
        OperationResolutionV1,
        REASON_ACCOUNT_LINK_CREDENTIAL_EXPIRED,
        SubjectKind,
        SubjectRefV1,
        ToolDefinitionV1,
        ToolKind,
    )
    from secure_tool_broker import janitor
    from secure_tool_broker.access_gate import BrokerAccessGate
    from secure_tool_broker.credential_diagnostics import CREDENTIAL_EXPIRED
    from secure_tool_broker.sealbox_cli import first_json_value
    from storage.access_repository import AccessRepository
    from storage.config import resolve_storage_settings
    from tests.broker_access_support import broker_authority_verifier

    monkeypatch.setenv("SECURE_TOOL_BROKER_DEFAULT_CREDENTIAL_WRITE_SOURCE", "sealbox")
    monkeypatch.setenv("TEAM_INSTANCE_NAME", "live-temp-cred")
    credential_catalog._SECRET_CACHE.clear()

    team_id = "team-live-temp"
    person_id = "live-temp-alice"
    scope = CredentialOwnerScope.user(person_id)

    # 1. Store an initial lasting credential (Sealbox version 1, no TTL).
    v1_saved = credential_catalog.collect_credential(
        {
            "credential_key": "live_temp_api",
            "display_name": "Live Temp API",
            "store_target": "sealbox",
            "fields": [{"name": "api_token", "kind": "token", "visibility": "secret", "value_source": "user_input"}],
        },
        {"api_token": "lasting-v1-secret"},
        scope=scope,
    )
    assert v1_saved.status == "success", v1_saved.error

    # 2. Overwrite the same key with a short-lived temporary credential (Sealbox version 2 with --ttl 2).
    short_expiry = (datetime.now(timezone.utc) + timedelta(seconds=2)).replace(microsecond=0)
    if (short_expiry - datetime.now(timezone.utc)).total_seconds() < 1.2:
        short_expiry = short_expiry + timedelta(seconds=1)
    expiry_iso = short_expiry.isoformat().replace("+00:00", "Z")
    v2_saved = credential_catalog.collect_credential(
        {
            "credential_key": "live_temp_api",
            "display_name": "Live Temp API",
            "store_target": "sealbox",
            "fields": [{"name": "api_token", "kind": "token", "visibility": "secret", "value_source": "user_input"}],
        },
        {"api_token": "temporary-v2-secret"},
        scope=scope,
        expires_at=expiry_iso,
        allow_expiry_change=True,
    )
    assert v2_saved.status == "success", v2_saved.error
    assert v2_saved.content["expires_at"] == expiry_iso

    # Confirm the v2 value resolves before expiry.
    before_expiry = credential_catalog.resolve_secret_field("live_temp_api", "api_token", scope=scope)
    assert not hasattr(before_expiry, "status")
    assert before_expiry.value == "temporary-v2-secret"

    # Link the temporary credential to a private web API tool.
    access_store = AccessRepository(
        resolve_storage_settings({"backend": "sqlite", "sqlite": {"path": str(tmp_path / "access.db")}})
    )
    demo_tool = ToolDefinitionV1(
        tool_id="http:live_demo_api",
        kind=ToolKind.HTTP,
        display_name="Live Demo API",
        account=AccountMode.LINKED_CREDENTIAL,
        hosts=("live.demo.example",),
        credential_injections=(
            CredentialInjectionV1(
                placement=InjectionPlacement.HEADER,
                name="Authorization",
                field="api_token",
                template="Bearer {value}",
            ),
        ),
    )
    base_catalog = CatalogSource(None).current()
    custom_catalog = dataclasses.replace(base_catalog, tools={**base_catalog.tools, demo_tool.tool_id: demo_tool})
    gate = BrokerAccessGate(
        catalogs=SimpleNamespace(current=lambda: custom_catalog),  # type: ignore[arg-type]
        verifier=broker_authority_verifier(),
        team_id=team_id,
        access=None,
        links=access_store,
    )
    TeamAccountSharing(access_store, team_id).choose_tool(demo_tool, AccountSharing.PRIVATE, by="admin-1")
    access_store.create_link(
        AccountLinkV1(
            link_id="link-live-temp",
            team_id=team_id,
            tool_id="http:live_demo_api",
            owner_kind=LinkOwnerKind.PERSON,
            owner_id=person_id,
            purpose=LinkPurpose.ACCOUNT,
            credential_key="live_temp_api",
            injections=demo_tool.credential_injections,
            created_by=SubjectRefV1(kind=SubjectKind.USER, id=person_id),
            created_at_utc=datetime.now(timezone.utc) - timedelta(minutes=5),
        )
    )

    # Also write one standalone short-TTL secret in Alice's Sealbox tenant so cleanup-expired deletes it.
    alice_tenant_env = live_sealbox["tenant_env"](person_id)
    sealbox_key = "team-nats-agents:live-temp-cred:live_temp_api:api_token"
    direct_before = first_json_value(
        _run_cli(
            live_sealbox["cli"],
            ["secret", "get", sealbox_key, "--output", "json"],
            env=alice_tenant_env,
        ).stdout
    )
    assert isinstance(direct_before, dict)
    assert direct_before["version"] == 2
    assert direct_before["value"] == "temporary-v2-secret"
    sealbox_v2_expires_at = int(direct_before["expires_at"])
    # F19: Sealbox TTL rounds up so Sealbox never expires earlier than the catalog's expires_at.
    assert sealbox_v2_expires_at >= int(short_expiry.timestamp())

    _run_cli(
        live_sealbox["cli"],
        ["secret", "set", "standalone-expiring-secret", "--ttl", "1", "--output", "json"],
        env=alice_tenant_env,
        input_text="ephemeral-standalone-value",
    )

    # 3. Wait until after both the catalog expires_at and Sealbox's integer-second expires_at pass.
    wait_until = max(short_expiry.timestamp(), float(sealbox_v2_expires_at)) + 1.1
    wait_seconds = wait_until - time.time()
    if wait_seconds > 0:
        time.sleep(wait_seconds)

    # 4. Before any janitor run: Sealbox itself falls back to v1 once v2's TTL passes,
    # while every broker read path MUST refuse with credential_expired (never serve v1).
    direct_after = first_json_value(
        _run_cli(
            live_sealbox["cli"],
            ["secret", "get", sealbox_key, "--output", "json"],
            env=alice_tenant_env,
        ).stdout
    )
    assert isinstance(direct_after, dict)
    assert direct_after["version"] == 1
    assert direct_after["value"] == "lasting-v1-secret"

    meta = credential_catalog.get_credential_metadata("live_temp_api", scope=scope)
    assert meta.status == "error"
    assert meta.content["error_code"] == CREDENTIAL_EXPIRED

    resolved_after = credential_catalog.resolve_secret_field("live_temp_api", "api_token", scope=scope)
    assert hasattr(resolved_after, "status") and resolved_after.status == "error"
    assert resolved_after.content["error_code"] == CREDENTIAL_EXPIRED

    usable_link, expired_link = gate.resolve_account_link("http:live_demo_api", person_id)
    assert usable_link is None
    assert expired_link is not None and expired_link.link_id == "link-live-temp"
    gate_res = gate._with_account(
        OperationResolutionV1(
            tool_id="http:live_demo_api",
            operation="GET /v1/items",
            level=AccessLevel.READ,
            source=ClassificationSource.TRUSTED,
        ),
        person_id,
        {},
    )
    assert gate_res.allowed is False
    assert gate_res.reason_code == REASON_ACCOUNT_LINK_CREDENTIAL_EXPIRED

    # 5. Poison ambient broker env (SEALBOX_TOKEN / HOME config) and run janitor directly.
    poison_home = tmp_path / "poison-home"
    poison_home.mkdir()
    monkeypatch.setenv("SEALBOX_TOKEN", "poisoned-ambient-token")
    monkeypatch.setenv("HOME", str(poison_home))

    report = janitor.run_janitor_once(gate, tool_setup_recheck_days=0)
    assert report.job_errors == ()
    assert report.credentials.deleted == 1
    assert report.credentials.links_revoked == 1
    assert report.credentials.notices_sent == 1
    assert report.credentials.failed == 0
    assert report.sealbox_cleanup.unsupported_cli is False
    assert report.sealbox_cleanup.tenants_cleaned >= 1
    assert report.sealbox_cleanup.tenants_failed == 0
    assert report.sealbox_cleanup.tenants_timed_out == 0
    assert report.sealbox_cleanup.secrets_deleted >= 1

    # 6. Confirm catalog entry, ALL Sealbox versions (v1 and v2), the standalone expired secret, and the account link are gone, and 1 notice exists.
    assert "live_temp_api" not in credential_catalog.load_catalog(scope=scope).credentials
    for args in (
        ["secret", "get", sealbox_key],
        ["secret", "get", sealbox_key, "--version", "1"],
        ["secret", "get", sealbox_key, "--version", "2"],
        ["secret", "get", "standalone-expiring-secret"],
    ):
        missing = _run_cli_raw(live_sealbox["cli"], args, env=alice_tenant_env)
        assert missing.returncode != 0

    expected_actor = SubjectRefV1(kind=SubjectKind.ROLE, id=role_id(team_id, AGENT_ROLE_SYSTEM))
    revoked = access_store.get_link("link-live-temp")
    assert revoked is not None
    assert revoked.status is AccountLinkStatus.REVOKED
    assert revoked.revoked_by == expected_actor

    notices = [n for n, _read in access_store.notices_for(team_id, person_id=person_id, roles=())]
    assert len(notices) == 1
    assert notices[0].kind is AccessNoticeKind.CREDENTIAL_EXPIRED
    assert "/link http:live_demo_api" in notices[0].summary


@pytest.mark.asyncio
async def test_live_sealbox_capture_file_account_link_expiry_and_janitor(
    live_sealbox,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """B6: live sealbox-server/sealbox-cli captures a file, reads via account link, expires, and janitor cleans up."""

    from datetime import datetime, timedelta, timezone
    from types import SimpleNamespace

    from access_catalog.catalog import CatalogSource
    from access_control.account_sharing import TeamAccountSharing
    from access_control.entities import AGENT_ROLE_SYSTEM, role_id
    from custom_messages.contracts.access_v2 import (
        AccessLevel,
        AccessNoticeKind,
        AccountLinkStatus,
        AccountLinkV1,
        AccountMode,
        AccountSharing,
        ClassificationSource,
        LinkOwnerKind,
        LinkPurpose,
        OperationResolutionV1,
        SubjectKind,
        SubjectRefV1,
        ToolDefinitionV1,
        ToolKind,
    )
    from runtime_settings.instance_layout import InstanceLayout
    from secure_tool_broker import janitor
    from secure_tool_broker.access_gate import BrokerAccessGate
    from secure_tool_broker.credential_capture import NOTICE_STATUS_SENT
    from secure_tool_broker.credential_diagnostics import CREDENTIAL_EXPIRED
    from secure_tool_broker.credential_expiry import format_utc_timestamp
    from secure_tool_broker.defaults import ENV_NOTIFY_ON_AGENT_CAPTURE
    from secure_tool_broker.sealbox_cli import first_json_value
    from storage.access_repository import AccessRepository
    from storage.config import resolve_storage_settings
    from tests.broker_access_support import (
        TEST_TEAM,
        agent_context,
        caller_headers,
        broker_authority_verifier,
    )

    layout = InstanceLayout(tmp_path / "instance")
    person_id = "live-capture-alice"
    scratch_dir = layout.person_dir(person_id) / "scratch"
    scratch_dir.mkdir(parents=True, exist_ok=True)
    secret_value = "live-captured-secret-token-xyz"
    source_file = scratch_dir / "service_token.txt"
    source_file.write_text(f"{secret_value}\n", encoding="utf-8")

    monkeypatch.setenv("TEAM_INSTANCE_ROOT", str(layout.root))
    monkeypatch.setenv("SECURE_TOOL_BROKER_DEFAULT_CREDENTIAL_WRITE_SOURCE", "sealbox")
    monkeypatch.setenv("TEAM_INSTANCE_NAME", "live-capture-cred")
    monkeypatch.delenv(ENV_NOTIFY_ON_AGENT_CAPTURE, raising=False)
    credential_catalog._SECRET_CACHE.clear()

    team_id = TEST_TEAM
    scope = CredentialOwnerScope.user(person_id)

    access_store = AccessRepository(
        resolve_storage_settings({"backend": "sqlite", "sqlite": {"path": str(tmp_path / "access.db")}})
    )
    capture_tool = ToolDefinitionV1(
        tool_id="http:live_capture_api",
        kind=ToolKind.HTTP,
        display_name="Live Capture API",
        account=AccountMode.LINKED_CREDENTIAL,
        hosts=("capture.demo.example",),
        credential_injections=(
            CredentialInjectionV1(
                placement=InjectionPlacement.HEADER,
                name="Authorization",
                field="api_token",
                template="Bearer {value}",
            ),
        ),
    )
    base_catalog = CatalogSource(None).current()
    custom_catalog = dataclasses.replace(
        base_catalog,
        tools={**base_catalog.tools, capture_tool.tool_id: capture_tool},
    )
    gate = BrokerAccessGate(
        catalogs=SimpleNamespace(current=lambda: custom_catalog),  # type: ignore[arg-type]
        verifier=broker_authority_verifier(),
        team_id=team_id,
        access=None,
        links=access_store,
    )
    TeamAccountSharing(access_store, team_id).choose_tool(
        capture_tool, AccountSharing.PRIVATE, by="admin-1"
    )

    expiry = (datetime.now(timezone.utc) + timedelta(minutes=6)).replace(microsecond=0)
    expiry_iso = format_utc_timestamp(expiry)

    # 1. Capture the file through the real broker HTTP route.
    service = SecureToolBrokerService(token=BROKER_ROOT, access_gate=gate)
    async with TestClient(TestServer(service.build_app())) as client:
        response = await client.post(
            "/v1/tools/credential_catalog",
            headers=caller_headers(),
            json={
                "provider": "credential_catalog",
                "action": "credential.capture_file",
                "params": {
                    "path": "scratch/service_token.txt",
                    "credential_key": "live_captured_api",
                    "display_name": "Live Capture API",
                    "purpose": "Temporary API token captured from workspace file",
                    "field_name": "api_token",
                    "expires_at": expiry_iso,
                },
                "context": agent_context(person_id, named_agent_type="ResearchAgent"),
            },
        )
        body = await response.json()

    assert response.status == 200, body
    assert body["status"] == "success", body
    content = body["content"]
    assert content["status"] == "credential_captured"
    assert content["credential_key"] == "live_captured_api"
    assert content["field_name"] == "api_token"
    assert content["expires_at"] == expiry_iso
    assert content["source_file_deleted"] is True
    assert content["notice_sent"] is True
    assert content["notice_status"] == NOTICE_STATUS_SENT
    assert not source_file.exists()
    assert secret_value not in json.dumps(body, sort_keys=True)
    assert secret_value.encode("utf-8") not in (tmp_path / "credential_catalog.db").read_bytes()

    # Confirm the capture notice was stored without any secret.
    capture_notices = [n for n, _read in access_store.notices_for(team_id, person_id=person_id, roles=())]
    assert len(capture_notices) == 1
    assert capture_notices[0].kind is AccessNoticeKind.CREDENTIAL_CAPTURED
    assert "ResearchAgent" in capture_notices[0].summary
    assert "Live Capture API" in capture_notices[0].summary
    assert secret_value not in capture_notices[0].summary

    # Confirm the secret exists in live Sealbox with a real TTL under a fresh capture record name.
    alice_tenant_env = live_sealbox["tenant_env"](person_id)
    captured_row = credential_catalog.load_catalog(scope=scope).credentials["live_captured_api"]
    sealbox_key = captured_row.fields["api_token"].resolution_order[0].item_id
    assert sealbox_key is not None
    assert sealbox_key.startswith("agent-capture:live_captured_api:")
    assert sealbox_key.endswith(":api_token")
    direct_before = first_json_value(
        _run_cli(
            live_sealbox["cli"],
            ["secret", "get", sealbox_key, "--output", "json"],
            env=alice_tenant_env,
        ).stdout
    )
    assert isinstance(direct_before, dict)
    assert direct_before["value"] == secret_value
    sealbox_expires_at = int(direct_before["expires_at"])
    expected_expiry_ts = int(expiry.timestamp())
    assert expected_expiry_ts <= sealbox_expires_at <= expected_expiry_ts + 10

    # 2. Link the captured credential to the web API tool and send a real broker API request
    # through credential_catalog.api_request to a local echo server to verify live header injection.
    access_store.create_link(
        AccountLinkV1(
            link_id="link-live-capture",
            team_id=team_id,
            tool_id="http:live_capture_api",
            owner_kind=LinkOwnerKind.PERSON,
            owner_id=person_id,
            purpose=LinkPurpose.ACCOUNT,
            credential_key="live_captured_api",
            injections=capture_tool.credential_injections,
            created_by=SubjectRefV1(kind=SubjectKind.USER, id=person_id),
            created_at_utc=datetime.now(timezone.utc),
        )
    )
    usable_link, expired_link = gate.resolve_account_link("http:live_capture_api", person_id)
    assert usable_link is not None and usable_link.link_id == "link-live-capture"
    assert expired_link is None
    gate_res = gate._with_account(
        OperationResolutionV1(
            tool_id="http:live_capture_api",
            operation="GET /v1/status",
            level=AccessLevel.READ,
            source=ClassificationSource.TRUSTED,
        ),
        person_id,
        {},
    )
    assert gate_res.allowed is True
    assert gate_res.account_link is not None
    received_auth: list[str] = []

    class CaptureEchoHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            received_auth.append(self.headers.get("Authorization", ""))
            body = b'{"ok":true}'
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, _format: str, *_args: object) -> None:
            return

    echo = ThreadingHTTPServer(("127.0.0.1", 0), CaptureEchoHandler)
    thread = threading.Thread(target=echo.serve_forever, daemon=True)
    thread.start()
    try:
        api_context = ToolContext(
            canonical_user_id=person_id,
            principal_type="user",
            account_link=gate_res.account_link,
        )
        api_result = credential_catalog.api_request(
            {"method": "GET", "url": f"http://127.0.0.1:{echo.server_address[1]}/v1/status"},
            context=api_context,
        )
        assert api_result.status == "success", api_result
        assert secret_value not in json.dumps(api_result.content or {}, sort_keys=True)
    finally:
        echo.shutdown()
        echo.server_close()
        thread.join(timeout=3)
    assert received_auth == [f"Bearer {secret_value}"]

    # 3. Past expiry: immediate read and link checks refuse before the janitor runs.
    after_expiry = expiry + timedelta(seconds=2)
    meta_after = credential_catalog.get_credential_metadata("live_captured_api", scope=scope, now=after_expiry)
    assert meta_after.status == "error"
    assert meta_after.content["error_code"] == CREDENTIAL_EXPIRED

    resolved_after = credential_catalog.resolve_secret_field(
        "live_captured_api", "api_token", scope=scope, now=after_expiry
    )
    assert hasattr(resolved_after, "status") and resolved_after.status == "error"
    assert resolved_after.content["error_code"] == CREDENTIAL_EXPIRED

    usable_after, expired_after = gate.resolve_account_link(
        "http:live_capture_api", person_id, now=after_expiry
    )
    assert usable_after is None
    assert expired_after is not None and expired_after.link_id == "link-live-capture"

    # 4. Run the real janitor and confirm catalog entry, live Sealbox secret, and link are all gone.
    report = janitor.run_janitor_once(gate, tool_setup_recheck_days=0, now=after_expiry)
    assert report.job_errors == ()
    assert report.credentials.deleted == 1
    assert report.credentials.links_revoked == 1
    assert report.credentials.notices_sent == 1
    assert report.credentials.failed == 0

    assert "live_captured_api" not in credential_catalog.load_catalog(scope=scope).credentials
    missing = _run_cli_raw(
        live_sealbox["cli"],
        ["secret", "get", sealbox_key],
        env=alice_tenant_env,
    )
    assert missing.returncode != 0

    expected_actor = SubjectRefV1(kind=SubjectKind.ROLE, id=role_id(team_id, AGENT_ROLE_SYSTEM))
    revoked = access_store.get_link("link-live-capture")
    assert revoked is not None
    assert revoked.status is AccountLinkStatus.REVOKED
    assert revoked.revoked_by == expected_actor

    all_notices = [n for n, _read in access_store.notices_for(team_id, person_id=person_id, roles=())]
    assert len(all_notices) == 2
    assert {n.kind for n in all_notices} == {
        AccessNoticeKind.CREDENTIAL_CAPTURED,
        AccessNoticeKind.CREDENTIAL_EXPIRED,
    }
    expired_notice = next(n for n in all_notices if n.kind is AccessNoticeKind.CREDENTIAL_EXPIRED)
    assert "/link http:live_capture_api" in expired_notice.summary
