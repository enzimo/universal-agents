"""Unit tests for agent protocol 1 credential.form.* and tool.setup.* codecs, bridge, and outbox expiry."""

from __future__ import annotations

import asyncio
import json
import logging
import threading
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterator

import pytest

from assistant_gateway.protocol1_work import (
    build_credential_form_result_body,
    build_tool_setup_result_body,
)
from custom_agents.agent_runtime_state import (
    AgentRuntimeHousekeepingState,
    AgentStoreRegistry,
    AgentTurnExecutionState,
)
from custom_agents.protocol1_work import (
    build_credential_form_request_body,
    build_tool_setup_request_body,
    handle_agent_outbox_expired,
)
from custom_messages.contracts.credentials_v1 import (
    CredentialFormFieldSpec,
    CredentialTemplateVariant,
    SecureCredentialCollectionRequest,
    SecureCredentialCollectionResult,
    SecureCredentialFieldSpec,
    SignupAutomationRequest,
    ToolSetupRequestV1,
    ToolSetupResultV1,
)
from custom_messages.wire.frame import HEADER_KIND, Receiver, verify_frame
from custom_messages.wire.partitions import arrival_subject
from custom_transport.protocol1.authority_tokens import root_task_token
from custom_transport.protocol1.dead_letters import DeadLetterSetter
from protocol1_durable.durable_outbox import Protocol1DurableOutbox, sign_durable_frame
from storage.config import SqliteStorageSettings, StorageSettings
from storage.protocol1_replay_ledger import ReplayAdmission
from tests.gateway_test_support import InMemoryBlobStore as _InMemoryBlobStore
from tests.gateway_test_support import build_agent_forms_bridge as _build_agent_bridge
from tests.test_protocol1_durable_receiver import (
    INSTALLATION,
    TEAM,
    _BindOnlyFakeJetStream,
    _build_trust_and_hosts,
    _FakeClock,
    _FakeJetStreamMsg,
)
from tests.test_protocol1_trust_kernel import example_identity

PERSON_REF_ALICE = "p-AbCdEfGhIjKlMnOpQrStUv"
DELIVERY_REF = "dr_Wm9vbVJvb21XZWJDaGF0"


def _alice_token(
    env: dict[str, Any],
    clock: _FakeClock,
    *,
    root_task_id: str,
    request_id: str,
    **kwargs: Any,
) -> dict[str, Any]:
    return root_task_token(
        env["gw_id"],
        team=TEAM,
        person_ref=PERSON_REF_ALICE,
        root_task_id=root_task_id,
        request_id=request_id,
        issued=clock.now,
        **kwargs,
    )


def _enqueue_edge_request(
    outbox: Protocol1DurableOutbox,
    *,
    kind: str,
    body: dict[str, Any],
    authority: dict[str, Any],
    correlation: dict[str, Any],
) -> Any:
    return outbox.enqueue(
        kind=kind,
        team=TEAM,
        body=body,
        audience={"installation": INSTALLATION, "team": TEAM, "target": "edge", "id": "web"},
        agent="lead",
        authority=authority,
        correlation=correlation,
    )


@contextmanager
def _background_event_loop() -> Iterator[asyncio.AbstractEventLoop]:
    loop = asyncio.new_event_loop()
    ready = threading.Event()

    def _run() -> None:
        asyncio.set_event_loop(loop)
        ready.set()
        loop.run_forever()

    thread = threading.Thread(target=_run, daemon=True)
    thread.start()
    assert ready.wait(timeout=5.0)
    try:
        yield loop
    finally:
        loop.call_soon_threadsafe(loop.stop)
        thread.join(timeout=5.0)
        loop.close()


def _make_p1_wire_envelope_parts(to_routing_path: str) -> tuple[Any, Any]:
    from custom_messages.contracts.routing_v1 import (
        GatewayContext,
        MessageHeader,
        MessageMeta,
    )
    from custom_messages.enums import RequesterType

    return (
        MessageHeader(from_agent_id="gw_main", to_routing_path=to_routing_path),
        MessageMeta(
            from_agent_name="gw_main",
            requester_type=RequesterType.USER_REQUESTER,
            is_response_requested=False,
            gateway_context=GatewayContext(delivery_mode="interactive"),
        ),
    )


def _add_p1_user_task(
    manager: Any,
    task_id: str,
    *,
    problem_statement: str = "Store secret",
    correlation_id: str | None = None,
    conversation_id: str = "conv_c06",
    user_id: str = "user-1",
    with_signed_token: bool = True,
) -> None:
    from custom_messages.contracts.routing_v1 import (
        GatewayContext,
        MessageHeader,
        MessageMeta,
    )
    from custom_messages.contracts.task_v1 import Task
    from custom_messages.enums import MessageMetaType, RequesterType
    from tests.broker_access_support import signed_task_token

    gw_ctx = GatewayContext(
        delivery_ref=DELIVERY_REF,
        delivery_mode="interactive",
        canonical_user_id=user_id,
        task_context=signed_task_token(user_id, team_id=TEAM) if with_signed_token else None,
    )
    manager.add_task(
        Task(task_id=task_id, task_type=MessageMetaType.REQUEST, problem_statement=problem_statement),
        MessageHeader(from_agent_id="gw_main", response_routing_key="edge:web"),
        MessageMeta(
            from_agent_name="user",
            msg_correlation_id=correlation_id or f"corr_{task_id}",
            conversation_id=conversation_id,
            requester_type=RequesterType.USER_REQUESTER,
            gateway_context=gw_ctx,
        ),
        owner_person_id=user_id,
    )


def test_build_credential_form_request_body_handles_flows_defaults_and_safety_guards() -> None:
    # Empty fields on collect synthesize broker default username + password fields.
    collect_req = SecureCredentialCollectionRequest(
        credential_request_id="form_default",
        parent_task_id="task_1",
        service_name="Acme",
        credential_key="acme.login",
        purpose="Log in to Acme.",
        flow="credential_collection",
        user_approved=True,
    )
    body = build_credential_form_request_body(
        request=collect_req,
        root_task_id="task_1",
        delivery_ref=DELIVERY_REF,
    )
    assert body["flow"]["type"] == "collect"
    assert [f["name"] for f in body["flow"]["fields"]] == ["username", "password"]
    assert body["flow"]["store_target"] == "default"
    assert "session_key" not in body and "chat_id" not in body

    # CREDENTIAL_DELETION_FLOWS map to delete without collect-only fields.
    for deletion_flow in ("credential_deletion", "credential_delete", "delete_credential"):
        del_req = SecureCredentialCollectionRequest(
            credential_request_id="form_del",
            parent_task_id="task_1",
            service_name="Acme",
            credential_key="acme.login",
            purpose="Remove old key.",
            flow=deletion_flow,
            source="sealbox",
            source_item_id="item_1",
            user_approved=True,
        )
        del_body = build_credential_form_request_body(
            request=del_req,
            root_task_id="task_1",
            delivery_ref=DELIVERY_REF,
        )
        assert del_body["flow"] == {
            "type": "delete",
            "credential_key": "acme.login",
            "service_name": "Acme",
            "source": "sealbox",
            "source_item_id": "item_1",
        }

    # Explicit flow='signup' maps to collect (preserving signup_url) or manual_signup when automation_steps present.
    signup_collect = collect_req.model_copy(
        update={"flow": "signup", "signup_url": "https://acme.example.com/signup"}
    )
    assert build_credential_form_request_body(
        request=signup_collect, root_task_id="task_1", delivery_ref=DELIVERY_REF
    )["flow"]["type"] == "collect"
    signup_manual = signup_collect.model_copy(update={"automation_steps": ["Click register"]})
    assert build_credential_form_request_body(
        request=signup_manual, root_task_id="task_1", delivery_ref=DELIVERY_REF
    )["flow"]["type"] == "manual_signup"

    # manual_signup requires non-empty signup_url.
    bad_manual = collect_req.model_copy(update={"flow": "manual_signup", "signup_url": None})
    with pytest.raises(ValueError, match="signup_url"):
        build_credential_form_request_body(request=bad_manual, root_task_id="task_1", delivery_ref=DELIVERY_REF)

    # Secret field carrying a value fails closed.
    bad_secret = collect_req.model_copy(
        update={
            "fields": [
                SecureCredentialFieldSpec(
                    name="password",
                    kind="password",
                    visibility="secret",
                    value_source="user_input",
                    value="hunter2",
                )
            ]
        }
    )
    with pytest.raises(ValueError, match="Secret field"):
        build_credential_form_request_body(request=bad_secret, root_task_id="task_1", delivery_ref=DELIVERY_REF)

    # metadata_visible field cannot use a secret kind.
    bad_visible_kind = collect_req.model_copy(
        update={
            "fields": [
                SecureCredentialFieldSpec(
                    name="token_field",
                    kind="api_key",
                    visibility="metadata_visible",
                    value_source="user_input",
                )
            ]
        }
    )
    with pytest.raises(ValueError, match="secret kind"):
        build_credential_form_request_body(
            request=bad_visible_kind, root_task_id="task_1", delivery_ref=DELIVERY_REF
        )

    # template_variant requires template_variant_blob in UA1_BLOBS.
    with_variant = collect_req.model_copy(
        update={"template_variant": CredentialTemplateVariant(template={"service": "Acme"})}
    )
    with pytest.raises(ValueError, match="UA1_BLOBS"):
        build_credential_form_request_body(request=with_variant, root_task_id="task_1", delivery_ref=DELIVERY_REF)


@pytest.mark.asyncio
async def test_agent_bridge_sends_valid_credential_form_and_tool_setup_requests(tmp_path: Path) -> None:
    clock = _FakeClock()
    blob_store = _InMemoryBlobStore()
    env = _build_agent_bridge(tmp_path, clock, blob_store=blob_store)
    bridge = env["bridge"]
    authority = _alice_token(env, clock, root_task_id="task_root_1", request_id="req_root_1")

    form_req = SecureCredentialCollectionRequest(
        credential_request_id="form_send_1",
        parent_task_id="task_root_1",
        service_name="Analytics",
        credential_key="analytics.api_key",
        purpose="Read metrics.",
        fields=[
            SecureCredentialFieldSpec(
                name="api_key",
                kind="api_key",
                visibility="secret",
                value_source="user_input",
                form=CredentialFormFieldSpec(input_control="password", accept=["text/plain"]),
            )
        ],
        template_variant=CredentialTemplateVariant(
            template_id="tpl_var_1",
            template={"fields": ["api_key"]},
        ),
        save_template_variant_on_approval=True,
        user_approved=True,
        continue_task=True,
    )
    res_form = await bridge.send_credential_form_request(
        request=form_req,
        reply_edge="web",
        delivery_ref=DELIVERY_REF,
        authority=authority,
    )
    assert res_form.published is True

    setup_req = ToolSetupRequestV1(
        setup_request_id="setup_send_1",
        parent_task_id="task_root_1",
        tool_id="http:gitea",
        kind="external_step",
        owner="person",
        reason="Create a Gitea token.",
        step_id="create_token",
    )
    res_setup = await bridge.send_tool_setup_request(
        request=setup_req,
        reply_edge="web",
        delivery_ref=DELIVERY_REF,
        authority=authority,
    )
    assert res_setup.published is True

    signup_req = SignupAutomationRequest(
        signup_request_id="signup_send_1",
        parent_task_id="task_root_1",
        service_name="Acme",
        signup_url="https://acme.example.com/signup",
        desired_username="team-acme",
        credential_key="acme.login",
        password_field_name="account_password",
        store_target="sealbox",
        automation_steps=["Open signup page"],
        user_approved=True,
    )
    res_signup = await bridge.send_credential_form_request(
        request=signup_req,
        reply_edge="web",
        delivery_ref=DELIVERY_REF,
        authority=authority,
    )
    assert res_signup.published is True

    assert len(env["js"].published) == 3
    for idx, expected_kind in enumerate(
        ("credential.form.request", "tool.setup.request", "credential.form.request")
    ):
        subject, payload, headers = env["js"].published[idx]
        assert headers[HEADER_KIND] == expected_kind
        verified = verify_frame(
            payload,
            arrived_on=subject,
            headers=headers,
            receiver=Receiver(INSTALLATION, TEAM, "edge", "web", env["gw_id"].runtime),
            trust=env["trust"],
            now=clock.now,
            replay=lambda _key: None,
        )
        assert verified.frame.kind == expected_kind
        assert verified.authority is not None
        assert verified.authority.token.bound_to.id == "task_root_1"
    signup_frame = json.loads(env["js"].published[2][1].decode("utf-8"))
    assert signup_frame["body"]["flow"]["type"] == "manual_signup"
    assert signup_frame["body"]["flow"]["fields"][0]["value"] == "team-acme"
    assert signup_frame["body"]["flow"]["fields"][1]["value_source"] == "user_input"
    # Verify template_variant blob uploaded with owner=(req_root_1, PERSON_REF_ALICE).
    form_frame = json.loads(env["js"].published[0][1].decode("utf-8"))
    blob_sha = form_frame["body"]["template_variant"]["template"]["sha256"]
    _, blob_headers = blob_store._entries[blob_sha]
    assert blob_headers["UA-Blob-Request"] == "req_root_1"
    assert blob_headers["UA-Blob-Person"] == PERSON_REF_ALICE


@pytest.mark.asyncio
async def test_agent_bridge_receives_gateway_results_and_refuses_non_gateway_senders(tmp_path: Path) -> None:
    """A1, A2, A3: lead admits gateway-signed results and refuses forged non-gateway results."""

    clock = _FakeClock()
    env = _build_agent_bridge(tmp_path, clock)
    bridge = env["bridge"]
    _control_rx, inbox_rx = bridge.build_receivers(
        js=env["js"],
        live=env["lead_live"],
        dead_letter_setter=DeadLetterSetter(env["lead_live"]),
        installation=INSTALLATION,
        runtime_id=env["lead_id"].runtime,
        partition_count=8,
    )

    expires = datetime(2026, 12, 3, 15, 0, 0, tzinfo=timezone.utc)
    form_body = build_credential_form_result_body(
        SecureCredentialCollectionResult(
            credential_request_id="form_rx_1",
            parent_task_id="task_1",
            status="credential_stored",
            continue_task=True,
            credential_key="acme.api_key",
            service_name="Acme",
            metadata={
                "flow": "credential_collection",
                "purpose": "Fetch metrics.",
                "fields": {
                    "username": {
                        "kind": "username",
                        "visibility": "metadata_visible",
                        "value_source": "agent_supplied_metadata",
                        "value": "acme-bot",
                    },
                    "api_key": {
                        "kind": "api_key",
                        "visibility": "secret",
                        "value_source": "user_input",
                    },
                },
            },
            expires_at=expires,
            message="Stored.",
        )
    )
    setup_body = build_tool_setup_result_body(
        ToolSetupResultV1(
            setup_request_id="setup_rx_1",
            parent_task_id="task_1",
            status="completed",
            tool_id="http:gitea",
            kind="external_step",
            owner="person",
            source="person_action",
            attempt=1,
            step_id="create_token",
            message="Marked done.",
        )
    )

    gw_form = sign_durable_frame(
        identity=env["gw_id"],
        kind="credential.form.result",
        team=TEAM,
        body=form_body,
        audience={"installation": INSTALLATION, "team": TEAM, "target": "agent", "id": "lead"},
        issued_at=clock.now,
    )
    gw_setup = sign_durable_frame(
        identity=env["gw_id"],
        kind="tool.setup.result",
        team=TEAM,
        body=setup_body,
        audience={"installation": INSTALLATION, "team": TEAM, "target": "agent", "id": "lead"},
        issued_at=clock.now,
    )
    msg_form = _FakeJetStreamMsg(
        subject=arrival_subject(gw_form.subject, count=8),
        data=gw_form.frame_bytes,
        headers=gw_form.headers,
    )
    msg_setup = _FakeJetStreamMsg(
        subject=arrival_subject(gw_setup.subject, count=8),
        data=gw_setup.frame_bytes,
        headers=gw_setup.headers,
    )
    await inbox_rx._handle_message(msg_form)
    await inbox_rx._handle_message(msg_setup)
    assert msg_form.ack_calls == 1
    assert msg_setup.ack_calls == 1
    assert len(env["admitted_forms"]) == 1
    admitted_form = env["admitted_forms"][0].envelope.msg_content
    assert isinstance(admitted_form, SecureCredentialCollectionResult)
    assert admitted_form.metadata["flow"] == "credential_collection"
    assert admitted_form.metadata["fields"]["username"]["value"] == "acme-bot"
    assert admitted_form.metadata["fields"]["api_key"]["secret"] is True
    assert "value" not in admitted_form.metadata["fields"]["api_key"]
    assert admitted_form.expires_at == expires

    assert len(env["admitted_setups"]) == 1
    admitted_setup = env["admitted_setups"][0].envelope.msg_content
    assert isinstance(admitted_setup, ToolSetupResultV1)
    assert admitted_setup.kind == "external_step"
    assert admitted_setup.step_id == "create_token"
    assert admitted_setup.source == "person_action"

    # Non-gateway sender (worker_host) trying to forge credential.form.result or tool.setup.result is refused.
    worker_id = example_identity("worker-host-1", "test-worker-key-1", 3, {"researcher-2": "s-researcher-2-1"})
    for kind, body in (("credential.form.result", form_body), ("tool.setup.result", setup_body)):
        forged = sign_durable_frame(
            identity=worker_id,
            kind=kind,
            team=TEAM,
            body=body,
            audience={"installation": INSTALLATION, "team": TEAM, "target": "agent", "id": "lead"},
            agent="researcher-2",
            issued_at=clock.now,
        )
        msg_forged = _FakeJetStreamMsg(
            subject=arrival_subject(forged.subject, count=8),
            data=forged.frame_bytes,
            headers=forged.headers,
        )
        await inbox_rx._handle_message(msg_forged)
        assert msg_forged.ack_calls == 0
    await inbox_rx.stop(drain_holds=False)
    assert len(env["admitted_forms"]) == 1
    assert len(env["admitted_setups"]) == 1
    # Defense-in-depth: bridge handler itself also refuses non-gateway verified frames with DeliveryRefused("not_holder").
    from dataclasses import replace

    from storage.protocol1_durable_types import DeliveryRefused, DurableDelivery

    verified_gw = verify_frame(
        gw_setup.frame_bytes,
        arrived_on=gw_setup.subject,
        headers=gw_setup.headers,
        receiver=Receiver(INSTALLATION, TEAM, "agent", "lead", env["lead_id"].runtime),
        trust=env["trust"],
        now=clock.now,
        replay=lambda _k: None,
    )
    non_gw = replace(verified_gw, certificate=replace(verified_gw.certificate, roles=("worker_host",)))
    with pytest.raises(DeliveryRefused) as exc_info:
        await bridge.handle_inbox_delivery(
            DurableDelivery(
                verified=non_gw,
                admission=ReplayAdmission.from_verified(f"lead:{TEAM}", non_gw, now=clock.now),
                message=None,
                stored_at=clock.now,
                arrived_on=gw_setup.subject,
            )
        )
    assert exc_info.value.reason == "not_holder"


@pytest.mark.asyncio
async def test_handle_agent_outbox_expired_covers_form_and_setup_requests(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """C06: expired credential.form.request and tool.setup.request log task notes, fail waiting setup run, and notify person."""

    clock = _FakeClock()
    env = _build_agent_bridge(tmp_path, clock)
    outbox = env["outbox"]
    authority = _alice_token(env, clock, root_task_id="task_exp_1", request_id="req_exp_1")

    notes: list[tuple[str, str, dict[str, Any]]] = []
    applied_results: list[ToolSetupResultV1] = []

    class _FakeTaskManager:
        def get_task_info(self, task_id: str) -> Any:
            return SimpleNamespace(task=SimpleNamespace(task_id=task_id), header=None, meta=None)

        def log_agent_note(self, task_id: str, note: str, *, details: dict[str, Any]) -> None:
            notes.append((task_id, note, details))

    fake_agent = SimpleNamespace(
        id="lead",
        task_manager=_FakeTaskManager(),
        turn_execution=AgentTurnExecutionState(runtime_loop=asyncio.get_running_loop()),
    )

    import custom_agents.tool_setup_run_runtime as setup_rt

    async def _fake_apply(_agent: Any, result: ToolSetupResultV1) -> Any:
        applied_results.append(result)
        return setup_rt.AppliedPageResult(setup_rt.PageResultOutcome.APPLIED, None)

    async def _fake_continue(*_args: Any, **_kwargs: Any) -> None:
        return None

    monkeypatch.setattr(setup_rt, "apply_page_result", _fake_apply)
    monkeypatch.setattr(setup_rt, "continue_after_page_result", _fake_continue)

    form_entry = _enqueue_edge_request(
        outbox,
        kind="credential.form.request",
        body=build_credential_form_request_body(
            request=SecureCredentialCollectionRequest(
                credential_request_id="form_exp_1",
                parent_task_id="task_exp_1",
                service_name="Acme",
                credential_key="acme.key",
                purpose="Read data.",
                user_approved=True,
            ),
            root_task_id="task_exp_1",
            delivery_ref=DELIVERY_REF,
        ),
        authority=authority,
        correlation={"form_id": "form_exp_1", "task_id": "task_exp_1", "agent_id": "lead", "reply_edge": "web"},
    )
    setup_entry = _enqueue_edge_request(
        outbox,
        kind="tool.setup.request",
        body=build_tool_setup_request_body(
            request=ToolSetupRequestV1(
                setup_request_id="setup_exp_1",
                parent_task_id="task_exp_1",
                tool_id="http:gitea",
                kind="external_step",
                owner="person",
                reason="Create a Gitea token.",
                step_id="create_token",
            ),
            root_task_id="task_exp_1",
            delivery_ref=DELIVERY_REF,
        ),
        authority=authority,
        correlation={"setup_request_id": "setup_exp_1", "task_id": "task_exp_1", "agent_id": "lead", "reply_edge": "web"},
    )

    await handle_agent_outbox_expired(
        form_entry,
        team_id=TEAM,
        outbox_provider=lambda: outbox,
        agent_lookup=lambda _aid: fake_agent,
    )
    await handle_agent_outbox_expired(
        setup_entry,
        team_id=TEAM,
        outbox_provider=lambda: outbox,
        agent_lookup=lambda _aid: fake_agent,
    )

    assert len(notes) == 2
    assert notes[0][2]["form_id"] == "form_exp_1"
    assert notes[1][2]["setup_request_id"] == "setup_exp_1"
    assert len(applied_results) == 1
    assert applied_results[0].setup_request_id == "setup_exp_1"
    assert applied_results[0].status == "unavailable"
    assert applied_results[0].reason_code == "delivery_expired"
    assert applied_results[0].step_id == "create_token"

    active = env["outbox_repo"].list_due(owner_scope=outbox.owner_scope, now_utc=clock.now)
    notifies = [item for item in active if item.kind == "person.notify"]
    assert len(notifies) == 2
    texts = sorted(json.loads(item.primary_frame_text)["body"]["text"] for item in notifies)
    assert texts == [
        "A secure credential form request for your task could not be delivered before it expired.",
        "A tool setup request for your task could not be delivered before it expired.",
    ]


@pytest.mark.asyncio
async def test_handle_agent_outbox_expired_marshals_setup_run_onto_agent_runtime_loop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """C09: _fail_expired_tool_setup_run_piece runs apply/get_task_info/continue on owner_agent.turn_execution.runtime_loop."""

    caplog.set_level(logging.WARNING)
    clock = _FakeClock()
    env = _build_agent_bridge(tmp_path, clock)
    outbox = env["outbox"]
    authority = _alice_token(env, clock, root_task_id="task_loop_1", request_id="req_loop_1")
    caller_loop = asyncio.get_running_loop()
    observed_loops: dict[str, asyncio.AbstractEventLoop] = {}

    class _FakeOpsRuntime:
        async def run(self, fn: Any, *args: Any, **kwargs: Any) -> Any:
            observed_loops["ops_run"] = asyncio.get_running_loop()
            return fn(*args, **kwargs)

    class _FakeTaskManager:
        operations_runtime = _FakeOpsRuntime()

        def get_task_info(self, task_id: str) -> Any:
            return SimpleNamespace(task=SimpleNamespace(task_id=task_id), header="hdr", meta="meta")

        def log_agent_note(self, _task_id: str, _note: str, *, details: dict[str, Any]) -> None:
            del details

    import custom_agents.tool_setup_run_runtime as setup_rt

    async def _fake_apply(_agent: Any, result: ToolSetupResultV1) -> Any:
        observed_loops["apply"] = asyncio.get_running_loop()
        assert result.setup_request_id == "setup_loop_1"
        return setup_rt.AppliedPageResult(setup_rt.PageResultOutcome.APPLIED, None)

    async def _fake_continue(_agent: Any, _result: Any, _applied: Any, header: Any, meta: Any) -> None:
        observed_loops["continue"] = asyncio.get_running_loop()
        assert (header, meta) == ("hdr", "meta")

    monkeypatch.setattr(setup_rt, "apply_page_result", _fake_apply)
    monkeypatch.setattr(setup_rt, "continue_after_page_result", _fake_continue)

    setup_entry = _enqueue_edge_request(
        outbox,
        kind="tool.setup.request",
        body=build_tool_setup_request_body(
            request=ToolSetupRequestV1(
                setup_request_id="setup_loop_1",
                parent_task_id="task_loop_1",
                tool_id="http:gitea",
                kind="external_step",
                owner="person",
                reason="Create a Gitea token.",
                step_id="create_token",
            ),
            root_task_id="task_loop_1",
            delivery_ref=DELIVERY_REF,
        ),
        authority=authority,
        correlation={"setup_request_id": "setup_loop_1", "task_id": "task_loop_1", "agent_id": "lead", "reply_edge": "web"},
    )
    with _background_event_loop() as agent_loop:
        assert agent_loop is not caller_loop
        fake_agent = SimpleNamespace(id="lead", turn_execution=AgentTurnExecutionState(runtime_loop=agent_loop), task_manager=_FakeTaskManager())
        await handle_agent_outbox_expired(
            setup_entry,
            team_id=TEAM,
            outbox_provider=lambda: outbox,
            agent_lookup=lambda _aid: fake_agent,
        )
        assert observed_loops == {
            "apply": agent_loop,
            "ops_run": agent_loop,
            "continue": agent_loop,
        }

    # Stopped/closed agent loop raises retryable RuntimeError (never marks expired entry reported or runs on wrong loop).
    observed_loops.clear()
    with pytest.raises(RuntimeError, match="not running"):
        await handle_agent_outbox_expired(
            setup_entry,
            team_id=TEAM,
            outbox_provider=lambda: outbox,
            agent_lookup=lambda _aid: fake_agent,
        )
    assert observed_loops == {}
    assert "event=agent_protocol1_outbox_expired_setup_loop_stopped" in caplog.text


@pytest.mark.asyncio
async def test_c06_credential_form_result_duplicate_vs_terminal_ordering_and_unroutable_orphans(
    tmp_path: Path, monkeypatch, caplog
) -> None:
    """C06: duplicate detection precedes terminal/missing checks (including archived tasks), terminal tasks close via stored delivery_ref without resuming, and unroutable protocol 1 orphans skip cleanly."""

    from unittest.mock import AsyncMock

    from custom_agents import task_message_runtime
    from custom_agents.task_manager import TaskManager
    from custom_messages.enums import ProgressState
    from tests.broker_access_support import use_broker_authority_verifier
    from tests.protocol1_work_support import attach_agent_protocol1_work

    use_broker_authority_verifier()
    manager = TaskManager(db_path=str(tmp_path / "c06_manager.db"))
    manager.set_owner_identity("lead_c06", "TeamArchitect", TEAM, "TeamArchitect")
    from custom_agents import task_resume_runtime

    resume_mock = AsyncMock()
    monkeypatch.setattr(task_resume_runtime, "resume_task_with_directive", resume_mock)

    agent = SimpleNamespace(
        id="lead_c06",
        name="TeamArchitect",
        named_agent_type="TeamArchitect",
        team_id=TEAM,
        is_team_lead=True,
        task_manager=manager,
        runtime_housekeeping=AgentRuntimeHousekeepingState(agent_id_by_name={}),
        named_agent_type_queue_map={},
        logger=logging.getLogger("test.c06"),
        team_comms=SimpleNamespace(send_message=AsyncMock()),
        _extract_team_id_from_routing_value=lambda _r: TEAM,
        notify_context_after_turn=AsyncMock(),
        _complete_task_and_schedule_aar_review=AsyncMock(
            side_effect=lambda tid, ts: manager.complete_task(tid, ts)
        ),
        stores=AgentStoreRegistry(
            conversation_store=None,
            conversation_compactor=None,
            conversation_artifact_offloader=None,
            conversation_summary_generator=None,
        ),
    )
    p1 = attach_agent_protocol1_work(agent, tmp_path=tmp_path)

    p1_wire_header, p1_wire_meta = _make_p1_wire_envelope_parts("lead_c06")

    def _add_p1_task(task_id: str) -> None:
        _add_p1_user_task(manager, task_id)

    # 1. continue_task=True duplicate does not double-resume.
    _add_p1_task("task_c06_active")
    res_active = SecureCredentialCollectionResult(
        credential_request_id="cred_req_active",
        status="credential_stored",
        credential_key="api_key",
        service_name="Example",
        parent_task_id="task_c06_active",
        continue_task=True,
    )
    with caplog.at_level("INFO", logger="test.c06"):
        await task_message_runtime.handle_secure_credential_collection_result(
            agent, res_active, p1_wire_header, p1_wire_meta
        )
        await task_message_runtime.handle_secure_credential_collection_result(
            agent, res_active, p1_wire_header, p1_wire_meta
        )
    assert resume_mock.await_count == 1
    assert "event=secure_credential_result_duplicate_ignored" in caplog.text

    # 2. continue_task=False completes & archives the task; a duplicate afterward hits archived history and emits NO spurious orphaned task.result.
    caplog.clear()
    _add_p1_task("task_c06_completed")
    res_complete = SecureCredentialCollectionResult(
        credential_request_id="cred_req_complete",
        status="credential_stored",
        credential_key="api_key",
        service_name="Example",
        parent_task_id="task_c06_completed",
        continue_task=False,
    )
    with caplog.at_level("INFO", logger="test.c06"):
        await task_message_runtime.handle_secure_credential_collection_result(
            agent, res_complete, p1_wire_header, p1_wire_meta
        )
        assert manager.get_task_info("task_c06_completed") is None
        results_before_dup = len(p1.js.task_results())
        assert results_before_dup == 1
        await task_message_runtime.handle_secure_credential_collection_result(
            agent, res_complete, p1_wire_header, p1_wire_meta
        )
    assert len(p1.js.task_results()) == results_before_dup
    assert "event=secure_credential_result_duplicate_ignored" in caplog.text

    # 3. Non-duplicate late result for an already-terminal in-memory task closes via parent_task_info.header/meta without resuming.
    caplog.clear()
    _add_p1_task("task_c06_terminal")
    manager.update_main_task_state("task_c06_terminal", ProgressState.CANCELLED, "2026-11-30T12:00:00+00:00")
    res_late = SecureCredentialCollectionResult(
        credential_request_id="cred_req_late",
        status="credential_stored",
        credential_key="api_key",
        service_name="Example",
        parent_task_id="task_c06_terminal",
        continue_task=True,
    )
    with caplog.at_level("INFO", logger="test.c06"):
        await task_message_runtime.handle_secure_credential_collection_result(
            agent, res_late, p1_wire_header, p1_wire_meta
        )
        # Second delivery of that same late result is ignored as duplicate.
        await task_message_runtime.handle_secure_credential_collection_result(
            agent, res_late, p1_wire_header, p1_wire_meta
        )
    assert resume_mock.await_count == 1  # unchanged; never resumed terminal task
    terminal_results = [f for f in p1.js.task_results() if f.body["task_id"] == "task_c06_terminal"]
    assert len(terminal_results) == 1
    assert terminal_results[0].body["delivery_ref"] == DELIVERY_REF
    assert "event=secure_credential_result_terminal_task" in caplog.text
    assert "event=secure_credential_result_duplicate_ignored" in caplog.text

    # 4. Missing/pruned task with protocol 1 wire envelope (no delivery_ref / no reply route) skips cleanly without crashing.
    caplog.clear()
    res_orphan = SecureCredentialCollectionResult(
        credential_request_id="cred_req_orphan",
        status="credential_unavailable",
        credential_key="api_key",
        service_name="Example",
        parent_task_id="task_never_existed",
        continue_task=True,
    )
    with caplog.at_level("WARNING", logger="test.c06"):
        await task_message_runtime.handle_secure_credential_collection_result(
            agent, res_orphan, p1_wire_header, p1_wire_meta
        )
    assert "event=secure_credential_result_orphaned_unroutable" in caplog.text
    agent.team_comms.send_message.assert_not_awaited()


@pytest.mark.asyncio
async def test_tool_setup_result_terminal_task_uses_stored_delivery_ref_and_missing_task_skips_cleanly(
    tmp_path: Path, caplog
) -> None:
    """Protocol 1 tool.setup.result uses stored task header/meta for terminal tasks and skips unroutable orphans cleanly."""

    from unittest.mock import AsyncMock

    from custom_agents import tool_setup_runtime
    from custom_agents.task_manager import TaskManager
    from custom_messages.enums import ProgressState
    from tests.broker_access_support import use_broker_authority_verifier
    from tests.protocol1_work_support import attach_agent_protocol1_work

    use_broker_authority_verifier()
    manager = TaskManager(db_path=str(tmp_path / "setup_orphan.db"))
    manager.set_owner_identity("lead_setup", "TeamArchitect", TEAM, "TeamArchitect")
    agent = SimpleNamespace(
        id="lead_setup",
        name="TeamArchitect",
        named_agent_type="TeamArchitect",
        team_id=TEAM,
        is_team_lead=True,
        task_manager=manager,
        runtime_housekeeping=AgentRuntimeHousekeepingState(agent_id_by_name={}),
        named_agent_type_queue_map={},
        logger=logging.getLogger("test.setup_orphan"),
        team_comms=SimpleNamespace(send_message=AsyncMock()),
        _extract_team_id_from_routing_value=lambda _r: TEAM,
    )
    p1 = attach_agent_protocol1_work(agent, tmp_path=tmp_path)

    p1_wire_header, p1_wire_meta = _make_p1_wire_envelope_parts("lead_setup")

    # Terminal in-memory task closes cleanly via stored edge:web + delivery_ref.
    _add_p1_user_task(
        manager,
        "task_setup_term",
        problem_statement="Link account",
        correlation_id="corr_term",
        conversation_id="conv_term",
    )
    manager.update_main_task_state("task_setup_term", ProgressState.CANCELLED, "2026-11-30T12:00:00+00:00")
    await tool_setup_runtime.handle_tool_setup_result(
        agent,
        ToolSetupResultV1(
            setup_request_id="setup_term_1",
            status="completed",
            parent_task_id="task_setup_term",
            tool_id="cli:github",
            kind="sign_in",
            owner="person",
        ),
        p1_wire_header,
        p1_wire_meta,
    )
    [frame] = p1.js.task_results()
    assert frame.body["task_id"] == "task_setup_term"
    assert frame.body["delivery_ref"] == DELIVERY_REF

    # Missing task with no wire delivery_ref logs warning and returns cleanly without crashing.
    with caplog.at_level("WARNING", logger="test.setup_orphan"):
        await tool_setup_runtime.handle_tool_setup_result(
            agent,
            ToolSetupResultV1(
                setup_request_id="setup_missing_1",
                status="expired",
                parent_task_id="task_does_not_exist",
                tool_id="cli:github",
                kind="sign_in",
                owner="person",
            ),
            p1_wire_header,
            p1_wire_meta,
        )
    assert "event=tool_setup_result_orphaned_unroutable" in caplog.text
    agent.team_comms.send_message.assert_not_awaited()


@pytest.mark.asyncio
async def test_non_lead_worker_bridge_refuses_credential_form_and_tool_setup_results(
    tmp_path: Path,
) -> None:
    """F9 / GEN-2: non-lead worker bridges do not attach result handlers and refuse gateway results with not_holder."""

    from unittest.mock import AsyncMock

    from custom_agents.protocol1_work import build_agent_protocol1_work_bridge
    from storage.protocol1_durable_types import DeliveryRefused, DurableDelivery

    clock = _FakeClock()
    trust, gw_id, _lead_id, _nc, _gw_live, _lead_live = _build_trust_and_hosts(tmp_path, clock, partition_count=8)
    js = _BindOnlyFakeJetStream()
    storage = StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "worker.db")))
    worker_id = example_identity("worker-host-1", "test-worker-key-1", 3, {"researcher-2": "s-researcher-2-1"})
    from custom_agents.agent_runtime_state import AgentProtocol1Collaborators

    worker_agent = SimpleNamespace(
        id="researcher-2",
        name="Researcher",
        team_id=TEAM,
        is_team_lead=False,
        protocol1=AgentProtocol1Collaborators(),
        deferred_inbox=SimpleNamespace(admit_with_replay=AsyncMock()),
        task_manager=SimpleNamespace(
            storage_settings=storage,
            get_task_info=lambda _tid: None,
        ),
        logger=logging.getLogger("test.worker_p1_bridge"),
    )
    fake_host = SimpleNamespace(
        identity=worker_id,
        live=_gw_live,
        js=js,
        loop=None,
        agents={},
    )
    bridge = build_agent_protocol1_work_bridge(
        worker_agent,
        fake_host,
        inbox_ready=lambda: True,
        on_admitted=lambda: None,
    )
    assert bridge._agent_role == "worker"
    assert bridge._on_credential_form_result is None
    assert bridge._on_tool_setup_result is None

    form_body = build_credential_form_result_body(
        SecureCredentialCollectionResult(
            credential_request_id="form_to_worker",
            status="credential_stored",
            credential_key="example.api",
            service_name="Example",
            parent_task_id="task_w_1",
            continue_task=True,
        )
    )
    setup_body = build_tool_setup_result_body(
        ToolSetupResultV1(
            setup_request_id="setup_to_worker",
            status="completed",
            parent_task_id="task_w_1",
            tool_id="cli:github",
            kind="sign_in",
            owner="person",
        )
    )
    for kind, body in (("credential.form.result", form_body), ("tool.setup.result", setup_body)):
        signed = sign_durable_frame(
            identity=gw_id,
            kind=kind,
            team=TEAM,
            body=body,
            audience={"installation": INSTALLATION, "team": TEAM, "target": "agent", "id": "researcher-2"},
            issued_at=clock.now,
        )
        verified = verify_frame(
            signed.frame_bytes,
            arrived_on=signed.subject,
            headers=signed.headers,
            receiver=Receiver(INSTALLATION, TEAM, "agent", "researcher-2", worker_id.runtime, agent_role="worker"),
            trust=trust,
            now=clock.now,
            replay=lambda _k: None,
        )
        delivery = DurableDelivery(
            verified=verified,
            admission=ReplayAdmission.from_verified(f"agent:{TEAM}:researcher-2", verified, now=clock.now),
            message=None,
            stored_at=clock.now,
            arrived_on=signed.subject,
        )
        with pytest.raises(DeliveryRefused) as exc_info:
            await bridge.handle_inbox_delivery(delivery)
        assert exc_info.value.reason == "not_holder"
    worker_agent.deferred_inbox.admit_with_replay.assert_not_awaited()


@pytest.mark.asyncio
async def test_credential_form_result_retry_after_transient_error_and_cross_lead_archived_dedupe(
    tmp_path: Path,
) -> None:
    """F5 / CON-1: transient failures retry without stranding waiting tasks, and replacement leads see archived history."""

    from unittest.mock import AsyncMock, patch

    from custom_agents.deferred_message_runtime import (
        DeferredInboxOwner,
        DeferredMessageInbox,
    )
    from custom_agents.task_manager import TaskManager
    from custom_agents.task_message_runtime import (
        SECURE_CREDENTIAL_RESULT_EVENT,
        _credential_result_already_recorded,
        handle_secure_credential_collection_result,
    )
    from custom_messages.contracts.envelope_v1 import MessageEnvelope
    from custom_messages.contracts.routing_v1 import (
        GatewayContext,
        MessageHeader,
        MessageMeta,
    )
    from custom_messages.contracts.task_v1 import Task
    from custom_messages.enums import MessageMetaType, ProgressState, RequesterType
    from storage.config import resolve_storage_settings
    from storage.runtime_state_repository import create_runtime_state_repository

    def _make_agent(db_path: Path, agent_id: str, *, team_id: str = TEAM):
        settings = resolve_storage_settings({"backend": "sqlite", "sqlite": {"path": str(db_path)}})
        tm = TaskManager(db_path=str(db_path), storage_settings=settings)
        tm.set_owner_identity(
            agent_id=agent_id,
            agent_name="TeamLead",
            team_id=team_id,
            named_agent_type="TeamArchitect",
        )
        repo = create_runtime_state_repository(settings)
        logger = logging.getLogger(f"test.con1.{agent_id}")
        inbox = DeferredMessageInbox(
            owner=DeferredInboxOwner(
                agent_id=agent_id,
                agent_name="TeamLead",
                team_id=team_id,
                named_agent_type="TeamArchitect",
            ),
            repository=repo,
            is_execution_cancelled=AsyncMock(return_value=False),
            logger=logger,
        )

        async def _complete(task_id: str, ts: str) -> None:
            tm.complete_task(task_id, ts)

        return SimpleNamespace(
            id=agent_id,
            name="TeamLead",
            team_id=team_id,
            named_agent_type="TeamArchitect",
            task_manager=tm,
            deferred_inbox=inbox,
            logger=logger,
            runtime_housekeeping=AgentRuntimeHousekeepingState(agent_id_by_name={}),
            named_agent_type_queue_map={},
            notify_context_after_turn=AsyncMock(),
            _complete_task_and_schedule_aar_review=AsyncMock(side_effect=_complete),
            _extract_team_id_from_routing_value=lambda _r: None,
            stores=AgentStoreRegistry(
                conversation_store=None,
                conversation_compactor=None,
                conversation_artifact_offloader=None,
                conversation_summary_generator=None,
            ),
        )

    def _add_waiting(tm: TaskManager, task_id: str) -> None:
        tm.add_task(
            Task(task_id=task_id, task_type=MessageMetaType.REQUEST, problem_statement="Store API key"),
            MessageHeader(from_agent_id="gateway-1", to_routing_path="lead-1", response_routing_key="edge:web"),
            MessageMeta(
                from_agent_name="gateway-1",
                msg_correlation_id="corr-1",
                conversation_id="conv-1",
                requester_type=RequesterType.USER_REQUESTER,
                gateway_context=GatewayContext(delivery_ref=DELIVERY_REF, delivery_mode="interactive"),
            ),
            owner_person_id="person-1",
        )
        tm.update_main_task_state(task_id, ProgressState.WAITING, "2026-11-30T20:00:00Z")

    def _result_env(task_id: str, form_id: str, *, continue_task: bool) -> MessageEnvelope:
        return MessageEnvelope(
            msg_content=SecureCredentialCollectionResult(
                credential_request_id=form_id,
                parent_task_id=task_id,
                status="credential_stored",
                credential_key="example_key",
                service_name="ExampleService",
                continue_task=continue_task,
                metadata={"flow": "credential_collection"},
                message="Stored.",
            ),
            msg_header=MessageHeader(
                message_id=f"msg-{form_id}",
                from_agent_id="gateway-1",
                to_routing_path="lead-1",
            ),
            msg_meta=MessageMeta(
                from_agent_name="gateway-1",
                requester_type=RequesterType.USER_REQUESTER,
                gateway_context=GatewayContext(delivery_mode="interactive"),
            ),
        )

    # Case A: continue_task=False fails transiently in _send_terminal_task_response, then retries and completes.
    db_a = tmp_path / "case_a.db"
    agent_a = _make_agent(db_a, "lead-1")
    _add_waiting(agent_a.task_manager, "task-term")
    env_a = _result_env("task-term", "form-term", continue_task=False)
    await agent_a.deferred_inbox.admit(env_a)
    send_calls = 0

    async def _flaky_send(*args, **kwargs):
        nonlocal send_calls
        send_calls += 1
        if send_calls == 1:
            raise RuntimeError("transient outbox error")
        return Task(task_id="task-term", task_type=MessageMetaType.RESPONSE, answer="done")

    async def _dispatch_a(e: MessageEnvelope) -> None:
        await handle_secure_credential_collection_result(agent_a, e.msg_content, e.msg_header, e.msg_meta)

    with patch("custom_agents.task_message_runtime._send_terminal_task_response", side_effect=_flaky_send):
        assert await agent_a.deferred_inbox.drain(dispatch=_dispatch_a, available=lambda: True) is False
        assert len(agent_a.deferred_inbox) == 1
        assert await agent_a.deferred_inbox.drain(dispatch=_dispatch_a, available=lambda: True) is True
        assert send_calls == 2
        assert agent_a._complete_task_and_schedule_aar_review.await_count == 1
        assert agent_a.task_manager.get_task_info("task-term") is None  # completed and archived

        # Duplicate replay on replacement lead-2 is detected via cross-lead archived lookup!
        agent_a_lead2 = _make_agent(db_a, "lead-2")
        assert (
            await _credential_result_already_recorded(
                agent_a_lead2,
                parent_task_id="task-term",
                credential_request_id="form-term",
                parent_task_info=None,
            )
            is True
        )
        # Different team must NOT match archived task.
        agent_other_team = _make_agent(db_a, "lead-other", team_id="other_team")
        assert (
            await _credential_result_already_recorded(
                agent_other_team,
                parent_task_id="task-term",
                credential_request_id="form-term",
                parent_task_info=None,
            )
            is False
        )

    # Case B: continue_task=True fails transiently in resume_task_with_directive, retries cleanly, then deduplicates.
    agent_b = _make_agent(tmp_path / "case_b.db", "lead-1")
    _add_waiting(agent_b.task_manager, "task-cont")
    env_b = _result_env("task-cont", "form-cont", continue_task=True)
    await agent_b.deferred_inbox.admit(env_b)
    resume_calls = 0

    async def _flaky_resume(*args, **kwargs):
        nonlocal resume_calls
        resume_calls += 1
        if resume_calls == 1:
            raise RuntimeError("transient resume error")

    async def _dispatch_b(e: MessageEnvelope) -> None:
        await handle_secure_credential_collection_result(agent_b, e.msg_content, e.msg_header, e.msg_meta)

    with patch("custom_agents.task_resume_runtime.resume_task_with_directive", side_effect=_flaky_resume):
        assert await agent_b.deferred_inbox.drain(dispatch=_dispatch_b, available=lambda: True) is False
        assert len(agent_b.deferred_inbox) == 1
        assert await agent_b.deferred_inbox.drain(dispatch=_dispatch_b, available=lambda: True) is True
        assert resume_calls == 2
        # Duplicate after successful resume is ignored without calling resume a 3rd time.
        await _dispatch_b(env_b)
        assert resume_calls == 2
        info_b = agent_b.task_manager.get_task_info("task-cont")
        assert info_b is not None
        event_entries = [
            e for e in info_b.task.execution_history if (e.details or {}).get("event") == SECURE_CREDENTIAL_RESULT_EVENT
        ]
        assert len(event_entries) == 1


def test_legacy_delegate_credential_refusal_path_removed_in_step7a() -> None:
    """Step 7a (A5): is_legacy_delegate_credential_refusal is deleted and legacy NATS delivery is removed."""

    import custom_messages.contracts.credentials_v1 as creds_mod
    from custom_agents.strands_agent import UniversalAgent

    assert not hasattr(creds_mod, "is_legacy_delegate_credential_refusal")
    assert not hasattr(UniversalAgent, "on_nats_delivery")


@pytest.mark.asyncio
async def test_f6_expired_credential_form_request_admits_unavailable_and_unblocks_waiting_task(
    tmp_path: Path,
) -> None:
    """F6 / FA-1: expired credential.form.request admits credential_unavailable on owner_agent.turn_execution.runtime_loop
    so the waiting task fails (continue_task=False) or resumes (continue_task=True), and raises retryably
    when the agent loop is not running."""

    from unittest.mock import AsyncMock, patch

    from custom_agents.runtime_snapshot_codec import capture_runtime_snapshot
    from custom_agents.task_message_runtime import (
        SECURE_CREDENTIAL_RESULT_EVENT,
        SECURE_CREDENTIAL_RESULT_HANDLED_EVENT,
        handle_secure_credential_collection_result,
    )
    from custom_agents.task_wait_reasons import SavedWork, saved_wait_reason
    from custom_messages.contracts.routing_v1 import (
        GatewayContext,
        MessageHeader,
        MessageMeta,
    )
    from custom_messages.contracts.runtime_snapshot_v3 import (
        BATCH_WAITING_EXTERNAL_RESULT,
    )
    from custom_messages.contracts.task_v1 import Task
    from custom_messages.enums import MessageMetaType, ProgressState, RequesterType
    from tests.test_turn_action_outbox import _make_agent, _make_task_manager

    clock = _FakeClock()
    env = _build_agent_bridge(tmp_path, clock)
    outbox = env["outbox"]

    for idx, continue_task in enumerate((False, True), start=1):
        task_id = f"task_f6_exp_{idx}"
        form_id = f"form_f6_exp_{idx}"
        tm_dir = tmp_path / f"agent_f6_{idx}"
        tm_dir.mkdir(parents=True, exist_ok=True)
        tm = _make_task_manager(tm_dir, owner_id="lead")
        agent = _make_agent(tm_dir, task_manager=tm)
        agent.team_id = TEAM
        agent.is_team_lead = True
        agent.turn_execution.runtime_loop = asyncio.get_running_loop()

        header = MessageHeader(from_agent_id="gateway", to_routing_path="lead", response_routing_key="edge:web")
        meta = MessageMeta(
            from_agent_name="person",
            requester_type=RequesterType.USER_REQUESTER,
            gateway_context=GatewayContext(delivery_ref=DELIVERY_REF),
        )
        agent.task_manager.add_task(
            Task(task_id=task_id, task_type=MessageMetaType.REQUEST, problem_statement="Store API key"),
            header,
            meta,
            owner_person_id="usr_alice",
        )
        batch = agent.task_manager.runtime_operations_coordinator.create_turn_action_batch(
            task_id,
            [
                {
                    "action_type": "secure_credential_collection_request",
                    "action": {"action_type": "secure_credential_collection_request"},
                    "task_id": None,
                    "incoming_header": header.model_dump(mode="json"),
                    "incoming_meta": meta.model_dump(mode="json"),
                    "recoverability": "automatic_retry",
                }
            ],
        )
        assert batch is not None
        agent.task_manager.runtime_operations_coordinator.mark_turn_action_batch_status(batch.batch_id, BATCH_WAITING_EXTERNAL_RESULT)
        agent.task_manager.update_main_task_state(task_id, ProgressState.WAITING, clock.now.isoformat())

        authority = root_task_token(
            env["gw_id"],
            team=TEAM,
            person_ref=PERSON_REF_ALICE,
            root_task_id=task_id,
            request_id=f"req_f6_{idx}",
            issued=clock.now,
        )
        entry = outbox.enqueue(
            kind="credential.form.request",
            team=TEAM,
            body=build_credential_form_request_body(
                request=SecureCredentialCollectionRequest(
                    credential_request_id=form_id,
                    parent_task_id=task_id,
                    service_name="Acme",
                    credential_key="acme.key",
                    purpose="Store key.",
                    continue_task=continue_task,
                ),
                root_task_id=task_id,
                delivery_ref=DELIVERY_REF,
            ),
            audience={"installation": INSTALLATION, "team": TEAM, "target": "edge", "id": "web"},
            agent="lead",
            authority=authority,
            correlation={"form_id": form_id, "task_id": task_id, "agent_id": "lead", "reply_edge": "web"},
        )

        # While turn_execution.runtime_loop is None, handle_agent_outbox_expired raises retryable RuntimeError and does not admit.
        agent.turn_execution.runtime_loop = None
        with pytest.raises(RuntimeError, match="not running"):
            await handle_agent_outbox_expired(
                entry,
                team_id=TEAM,
                outbox_provider=lambda: outbox,
                agent_lookup=lambda _aid: agent,
            )
        assert len(agent.deferred_inbox) == 0

        # Once turn_execution.runtime_loop is running, handle_agent_outbox_expired admits synthetic credential_unavailable cleanly.
        agent.turn_execution.runtime_loop = asyncio.get_running_loop()
        agent.should_exit.set()  # prevent background drain task so we drive dispatch deterministically below
        await handle_agent_outbox_expired(
            entry,
            team_id=TEAM,
            outbox_provider=lambda: outbox,
            agent_lookup=lambda _aid: agent,
        )
        assert len(agent.deferred_inbox) == 1

        resumed_directives: list[str] = []

        async def _fake_resume(_agent: Any, task_info: Any, directive: str) -> None:
            resumed_directives.append(directive)
            agent.task_manager.update_main_task_state(
                task_info.task.task_id, ProgressState.IN_PROGRESS, clock.now.isoformat()
            )

        async def _dispatch(e: Any) -> None:
            await handle_secure_credential_collection_result(agent, e.msg_content, e.msg_header, e.msg_meta)

        with (
            patch("custom_agents.task_message_runtime._publish_task_response", new=AsyncMock(side_effect=lambda _a, *, response_task, **_kw: response_task)),
            patch("custom_agents.task_resume_runtime.resume_task_with_directive", side_effect=_fake_resume),
        ):
            assert await agent.deferred_inbox.drain(dispatch=_dispatch, available=lambda: True) is True

        info = agent.task_manager.get_task_info(task_id)
        if continue_task:
            assert info is not None
            assert info.state == ProgressState.IN_PROGRESS
            assert len(resumed_directives) == 1
            events = {(h.details or {}).get("event") for h in info.task.execution_history}
            assert SECURE_CREDENTIAL_RESULT_EVENT in events
            assert SECURE_CREDENTIAL_RESULT_HANDLED_EVENT in events
            snap = capture_runtime_snapshot(agent.task_manager, plans_enabled=False, objectives_enabled=False)
            work = SavedWork.from_snapshot(snap, owner_agent_id="lead", now=clock.now)
            assert saved_wait_reason(work, work.tasks[task_id]) is None
        else:
            # Terminal failure archives or marks the task FAILED (never stranded in WAITING / outside_result).
            assert info is None or info.state == ProgressState.FAILED


@pytest.mark.asyncio
async def test_f7_expired_tool_setup_lazy_registration_retryable_errors_remote_cancel_and_blocking_io(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """F7 (FA-2, CON-2, GEN-4): lazy handler resolution, retryable error on None/stopped loop or handler
    exception, safe remote CancelledError handling in drain_once, and BlockingIOLane for task_manager."""

    import threading

    import custom_agents.protocol1_work as agent_p1_work
    from custom_agents.task_manager import TaskManager
    from custom_messages.contracts.routing_v1 import (
        GatewayContext,
        MessageHeader,
        MessageMeta,
    )
    from custom_messages.contracts.task_v1 import Task
    from custom_messages.enums import MessageMetaType, RequesterType
    from protocol1_durable.durable_outbox import Protocol1DurableOutbox

    clock = _FakeClock()
    env = _build_agent_bridge(tmp_path, clock)
    outbox_repo = env["outbox_repo"]
    authority = _alice_token(env, clock, root_task_id="task_f7_1", request_id="req_f7_1", lifetime_seconds=300)

    def _make_f7_outbox(suffix: str, agent_obj: Any) -> Protocol1DurableOutbox:
        outbox_box: list[Protocol1DurableOutbox] = []
        ob = Protocol1DurableOutbox(
            outbox_repo,
            js=env["js"],
            owner_scope=f"host:{TEAM}:f7_{suffix}",
            identity_provider=lambda: env["lead_id"],
            on_expired=lambda e: handle_agent_outbox_expired(
                e, team_id=TEAM, outbox_provider=lambda: outbox_box[0], agent_lookup=lambda _aid: agent_obj
            ),
            clock=clock,
        )
        outbox_box.append(ob)
        return ob

    def _enqueue_setup(outbox: Protocol1DurableOutbox, setup_id: str) -> Any:
        return _enqueue_edge_request(
            outbox,
            kind="tool.setup.request",
            body=build_tool_setup_request_body(
                request=ToolSetupRequestV1(
                    setup_request_id=setup_id,
                    parent_task_id="task_f7_1",
                    tool_id="http:gitea",
                    kind="sign_in",
                    owner="person",
                    reason="Sign in to Gitea.",
                ),
                root_task_id="task_f7_1",
                delivery_ref=DELIVERY_REF,
            ),
            authority=authority,
            correlation={"setup_request_id": setup_id, "task_id": "task_f7_1", "agent_id": "lead", "reply_edge": "web"},
        )

    # 1. Unwired port raises UnwiredPortError (a RuntimeError subclass, so outbox retries instead
    #    of silently dropping) and wire_agent_ports() binds PROTOCOL1_TOOL_SETUP_EXPIRY_PORT cleanly (F7 / C07).
    from custom_agents._ports import PROTOCOL1_TOOL_SETUP_EXPIRY_PORT
    from runtime_wiring import wire_agent_ports
    from ua_kernel.ports.errors import UnwiredPortError

    with PROTOCOL1_TOOL_SETUP_EXPIRY_PORT.override(None):
        with pytest.raises(UnwiredPortError):
            agent_p1_work._resolve_expired_tool_setup_handler()
        unreg_agent = SimpleNamespace(id="lead", turn_execution=AgentTurnExecutionState(runtime_loop=asyncio.get_running_loop()), task_manager=None)
        outbox_unreg = _make_f7_outbox("unreg", unreg_agent)
        entry_unreg = _enqueue_setup(outbox_unreg, "setup_f7_unreg")
        clock.advance(4000)
        res_unreg = await outbox_unreg.publish_entry(entry_unreg.message_id)
        assert res_unreg.expired is True
        assert res_unreg.entry.failure_reported_at_utc is None
        assert res_unreg.entry.report_attempt_count == 1

        wire_agent_ports()
        resolved = agent_p1_work._resolve_expired_tool_setup_handler()
        assert callable(resolved)

    # 2. turn_execution.runtime_loop is None never runs on host.loop and causes _report_expired to schedule retry (FA-2 / CON-2).
    ran_on_host: list[bool] = []

    async def _spy_handler(*_args: Any) -> None:
        ran_on_host.append(True)

    with PROTOCOL1_TOOL_SETUP_EXPIRY_PORT.override(
        SimpleNamespace(fail_unpublished_tool_setup_request=_spy_handler)  # type: ignore[arg-type]
    ):
        none_loop_agent = SimpleNamespace(id="lead", turn_execution=AgentTurnExecutionState(runtime_loop=None), task_manager=None)
        outbox_none = _make_f7_outbox("none", none_loop_agent)
        entry_none = _enqueue_setup(outbox_none, "setup_f7_none")
        clock.advance(4000)
        res_none = await outbox_none.publish_entry(entry_none.message_id)
        assert res_none.expired is True
        assert ran_on_host == []
        assert res_none.entry.failure_reported_at_utc is None
        assert res_none.entry.report_attempt_count == 1

    # 3. Handler exception propagates so _report_expired schedules retry instead of silently marking reported (FA-2).
    async def _failing_handler(*_args: Any) -> None:
        raise RuntimeError("transient db error")

    with PROTOCOL1_TOOL_SETUP_EXPIRY_PORT.override(
        SimpleNamespace(fail_unpublished_tool_setup_request=_failing_handler)  # type: ignore[arg-type]
    ):
        live_agent = SimpleNamespace(id="lead", turn_execution=AgentTurnExecutionState(runtime_loop=asyncio.get_running_loop()), task_manager=None)
        outbox_fail = _make_f7_outbox("fail", live_agent)
        entry_fail = _enqueue_setup(outbox_fail, "setup_f7_fail")
        clock.advance(4000)
        res_fail = await outbox_fail.publish_entry(entry_fail.message_id)
        assert res_fail.expired is True
        assert res_fail.entry.failure_reported_at_utc is None
        assert res_fail.entry.report_attempt_count == 1

    # 4. Remote agent_loop cancellation does NOT escape drain_once as CancelledError (CON-2).
    entered = threading.Event()

    async def _slow_handler(*_args: Any) -> None:
        entered.set()
        await asyncio.sleep(30)

    with PROTOCOL1_TOOL_SETUP_EXPIRY_PORT.override(
        SimpleNamespace(fail_unpublished_tool_setup_request=_slow_handler)  # type: ignore[arg-type]
    ):
        with _background_event_loop() as agent_loop:
            remote_agent = SimpleNamespace(id="lead", turn_execution=AgentTurnExecutionState(runtime_loop=agent_loop), task_manager=None)
            outbox_cancel = _make_f7_outbox("cancel", remote_agent)
            entry_cancel = _enqueue_setup(outbox_cancel, "setup_f7_cancel")
            clock.advance(4000)

            def _cancel_remote() -> None:
                if entered.wait(timeout=5.0):
                    agent_loop.call_soon_threadsafe(lambda: [t.cancel() for t in asyncio.all_tasks(agent_loop)])

            canceller = threading.Thread(target=_cancel_remote, daemon=True)
            canceller.start()
            handled = await outbox_cancel.drain_once()
            assert handled == 1

    reloaded_cancel = outbox_repo.get(entry_cancel.message_id)
    assert reloaded_cancel is not None
    assert reloaded_cancel.failure_reported_at_utc is None
    assert reloaded_cancel.report_attempt_count == 1

    # 5. TaskManager note mutations run through BlockingIOLane (operations_runtime.run), never the event-loop thread.
    tm_db = tmp_path / "f7_tm.db"
    tm = TaskManager(
        db_path=str(tm_db),
        storage_settings=StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tm_db))),
    )
    tm.set_owner_identity("lead", agent_name="TeamLead", team_id=TEAM, named_agent_type="TeamArchitect")
    tm.add_task(
        Task(task_id="task_f7_1", task_type=MessageMetaType.REQUEST, problem_statement="hi"),
        MessageHeader(from_agent_id="gateway", to_routing_path="lead", response_routing_key="edge:web"),
        MessageMeta(requester_type=RequesterType.USER_REQUESTER, gateway_context=GatewayContext(delivery_ref=DELIVERY_REF)),
        owner_person_id="usr_alice",
    )
    event_loop_tid = threading.get_ident()
    note_threads: list[int] = []
    orig_log_note = tm.log_agent_note

    def _spy_log_note(*args: Any, **kwargs: Any) -> Any:
        note_threads.append(threading.get_ident())
        return orig_log_note(*args, **kwargs)

    tm.log_agent_note = _spy_log_note  # type: ignore[method-assign]
    with PROTOCOL1_TOOL_SETUP_EXPIRY_PORT.override(
        SimpleNamespace(fail_unpublished_tool_setup_request=_spy_handler)  # type: ignore[arg-type]
    ):
        tm_agent = SimpleNamespace(id="lead", turn_execution=AgentTurnExecutionState(runtime_loop=asyncio.get_running_loop()), task_manager=tm)
        await handle_agent_outbox_expired(
            entry_fail,
            team_id=TEAM,
            outbox_provider=lambda: None,
            agent_lookup=lambda _aid: tm_agent,
        )
    assert len(note_threads) == 1
    assert note_threads[0] != event_loop_tid


@pytest.mark.asyncio
async def test_f18_send_credential_form_request_validates_body_and_identity_before_uploading_blob(
    tmp_path: Path,
) -> None:
    """F18 / FA-5: validation or identity failures never upload an orphaned template_variant blob to UA1_BLOBS."""

    clock = _FakeClock()
    put_calls: list[bytes] = []

    class _CountingBlobStore:
        async def put(self, data: bytes, **_kwargs: Any) -> dict[str, Any]:
            put_calls.append(data)
            return {
                "blob_id": "b-000000000000000000000001",
                "sha256": "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA",
                "size_bytes": len(data),
                "media_type": "application/json",
            }

    env = _build_agent_bridge(tmp_path, clock, blob_store=_CountingBlobStore())
    bridge = env["bridge"]
    authority = _alice_token(env, clock, root_task_id="task_f18_1", request_id="req_f18_1")
    variant = CredentialTemplateVariant(
        template_id="tpl_f18",
        template={"fields": [{"name": "username", "kind": "username", "visibility": "metadata_visible"}]},
    )

    # 1. Invalid delivery_ref fails before uploading blob.
    with pytest.raises(ValueError, match="delivery_ref"):
        await bridge.send_credential_form_request(
            request=SecureCredentialCollectionRequest(
                credential_request_id="form_f18_1",
                parent_task_id="task_f18_1",
                service_name="Acme",
                credential_key="acme.key",
                purpose="Store key.",
                template_variant=variant,
            ),
            reply_edge="web",
            delivery_ref="",
            authority=authority,
        )
    assert put_calls == []

    # 2. Schema-invalid manual_signup (missing signup_url) fails before uploading blob.
    with pytest.raises(ValueError, match="signup_url"):
        await bridge.send_credential_form_request(
            request=SecureCredentialCollectionRequest(
                credential_request_id="form_f18_2",
                parent_task_id="task_f18_1",
                service_name="Acme",
                credential_key="acme.key",
                purpose="Manual signup.",
                flow="manual_signup",
                template_variant=variant,
            ),
            reply_edge="web",
            delivery_ref=DELIVERY_REF,
            authority=authority,
        )
    assert put_calls == []

    # 3. Failing identity_provider raises before uploading blob.
    orig_id = bridge._identity_provider
    bridge._identity_provider = lambda: (_ for _ in ()).throw(RuntimeError("host not joined"))
    try:
        with pytest.raises(RuntimeError, match="host not joined"):
            await bridge.send_credential_form_request(
                request=SecureCredentialCollectionRequest(
                    credential_request_id="form_f18_3",
                    parent_task_id="task_f18_1",
                    service_name="Acme",
                    credential_key="acme.key",
                    purpose="Store key.",
                    template_variant=variant,
                ),
                reply_edge="web",
                delivery_ref=DELIVERY_REF,
                authority=authority,
            )
    finally:
        bridge._identity_provider = orig_id
    assert put_calls == []
