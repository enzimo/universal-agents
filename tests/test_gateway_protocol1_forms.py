"""Unit tests for gateway protocol 1 credential.form.* and tool.setup.* codecs and bridge."""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pytest

from assistant_gateway.domain.protocol1_ports import (
    GatewayCredentialFormResultDispatch,
    GatewayToolSetupResultDispatch,
)
from assistant_gateway.protocol1_work import (
    build_credential_form_result_body,
    build_tool_setup_result_body,
)
from custom_agents.protocol1_work import (
    build_credential_form_request_body,
    build_tool_setup_request_body,
)
from custom_messages.contracts.credentials_v1 import (
    CredentialFormFieldSpec,
    CredentialTemplateReference,
    CredentialTemplateVariant,
    SecureCredentialCollectionRequest,
    SecureCredentialCollectionResult,
    SecureCredentialFieldSpec,
    SignupAutomationRequest,
    ToolSetupRequestV1,
    ToolSetupResultV1,
)
from custom_messages.wire.frame import HEADER_ID, HEADER_KIND, HEADER_MSG_ID, Receiver, verify_frame
from custom_transport.protocol1.authority_tokens import root_task_token
from custom_transport.protocol1.blobs import BlobOwner, sha256_unpadded
from custom_transport.protocol1.dead_letters import DeadLetterSetter
from custom_transport.protocol1.durable_outbox import sign_durable_frame
from custom_transport.protocol1.durable_receiver import DeliveryRefused
from custom_transport.protocol1.work_blobs import encode_template_variant_blob
import custom_transport.protocol1.durable_outbox as durable_outbox_mod
from tests.test_gateway_protocol1_work import _setup_gateway_stack
from tests.test_protocol1_durable_receiver import (
    INSTALLATION,
    TEAM,
    _FakeClock,
    _FakeJetStreamMsg,
)
from tests.test_protocol1_trust_kernel import example_identity


class _InMemoryBlobStore:
    def __init__(self) -> None:
        self._entries: dict[str, tuple[bytes, dict[str, str]]] = {}

    async def put(
        self,
        data: bytes,
        *,
        media_type: str,
        owner: BlobOwner,
        name: str | None = None,
    ) -> dict[str, Any]:
        digest = sha256_unpadded(data)
        headers: dict[str, str] = {}
        if owner.request_id:
            headers["UA-Blob-Request"] = owner.request_id
        if owner.person_ref:
            headers["UA-Blob-Person"] = owner.person_ref
        self._entries[digest] = (bytes(data), headers)
        ref: dict[str, Any] = {"sha256": digest, "size": len(data), "media_type": media_type}
        if name:
            ref["name"] = name
        return ref

    async def get(self, ref: Any, *, max_bytes: int | None = None) -> bytes:
        _ = max_bytes
        digest = str(ref["sha256"]) if isinstance(ref, dict) else str(ref.sha256)
        return self._entries[digest][0]

PERSON_REF_ALICE = "p-AbCdEfGhIjKlMnOpQrStUv"
PERSON_REF_BOB = "p-BbCdEfGhIjKlMnOpQrStUv"
USER_ALICE = "user_alice"
USER_BOB = "user_bob"


def _add_session_and_request(
    stack: dict[str, Any],
    *,
    session_key: str = "website:web-chat:alice",
    owner: str = USER_ALICE,
    conversation_id: str | None = "conv_alice",
    task_id: str = "task_root_1",
    correlation_id: str = "corr_root_1",
    request_status: str = "running",
    request_conversation_id: str | None = "conv_alice",
) -> str:
    state_repo = stack["state_repo"]
    state_repo.upsert_session(
        session_key=session_key,
        channel_name="website",
        user_id=owner,
        chat_id="web-chat",
        conversation_id=conversation_id,
        last_task_id=task_id,
        manager_agent_id="lead",
        owner_canonical_user_id=owner,
    )
    stack["request_service"].record(
        correlation_id=correlation_id,
        session_key=session_key,
        request_kind="interactive",
        request_text="Help me connect a service",
        conversation_id=request_conversation_id,
        followup_to_task_id=None,
        status="pending",
        owner_canonical_user_id=owner,
        active_task_id=task_id,
        run_state="running",
    )
    if request_status != "running":
        stack["request_service"].update_status(correlation_id, request_status)
    return stack["delivery_refs"].ref(session_key)


def _configure_bridge_resolvers(stack: dict[str, Any], *, blob_store: Any = None) -> None:
    people = {PERSON_REF_ALICE: USER_ALICE, PERSON_REF_BOB: USER_BOB}
    stack["bridge"]._person_id_resolver = people.get
    stack["bridge"]._tool_setup_repository = stack["state_repo"]
    if blob_store is not None:
        stack["bridge"]._blob_store = blob_store


def _make_edge_receiver(stack: dict[str, Any]) -> Any:
    return stack["bridge"].build_edge_receivers(
        js=stack["js"],
        live=stack["gw_live"],
        dead_letter_setter=DeadLetterSetter(stack["gw_live"]),
        installation=INSTALLATION,
        runtime_id=stack["gw_id"].runtime,
    )[0]


def test_build_credential_form_result_body_maps_metadata_and_blocks_leaked_secrets() -> None:
    expires = datetime(2026, 12, 1, 18, 0, 0, tzinfo=timezone.utc)
    result = SecureCredentialCollectionResult(
        credential_request_id="form_1",
        parent_task_id="task_1",
        status="credential_stored",
        continue_task=True,
        credential_key="example_analytics.api_key",
        service_name="Example Analytics",
        display_name="Analytics Key",
        broker_session_id="AbCdEfGhIjKlMnOpQrStUv",
        metadata={
            "flow": "credential_collection",
            "purpose": "Query quarterly reports.",
            "fields": {
                "username": {
                    "kind": "username",
                    "visibility": "metadata_visible",
                    "value_source": "user_or_agent_supplied_metadata",
                    "secret": False,
                    "value": "team-analytics",
                },
                "api_key": {
                    "kind": "api_key",
                    "visibility": "secret",
                    "value_source": "user_input",
                    "secret": True,
                },
            },
        },
        expires_at=expires,
        message="Stored safely.",
        error="",
    )

    body = build_credential_form_result_body(result)

    assert body == {
        "form_id": "form_1",
        "task_id": "task_1",
        "status": "credential_stored",
        "continue_task": True,
        "credential_key": "example_analytics.api_key",
        "service_name": "Example Analytics",
        "display_name": "Analytics Key",
        "broker_session_id": "AbCdEfGhIjKlMnOpQrStUv",
        "flow": "collect",
        "message": "Stored safely.",
        "credential": {
            "fields": [
                {
                    "name": "username",
                    "kind": "username",
                    "visibility": "metadata_visible",
                    "value_source": "user_or_agent_supplied_metadata",
                    "value": "team-analytics",
                },
                {
                    "name": "api_key",
                    "kind": "api_key",
                    "visibility": "secret",
                    "value_source": "user_input",
                },
            ],
            "purpose": "Query quarterly reports.",
            "expires_at": "2026-12-01T18:00:00.000Z",
        },
    }

    # Short/empty broker_session_id is omitted (e.g. start failure without broker session).
    start_failed = SecureCredentialCollectionResult(
        credential_request_id="form_2",
        parent_task_id="task_1",
        status="credential_unavailable",
        continue_task=False,
        credential_key="example_analytics.api_key",
        service_name="Example Analytics",
        broker_session_id="short",
        metadata={"flow": "credential_deletion"},
        message="",
        error="Broker unreachable.",
    )
    failed_body = build_credential_form_result_body(start_failed)
    assert "broker_session_id" not in failed_body
    assert "message" not in failed_body
    assert failed_body["flow"] == "delete"
    assert failed_body["error"] == "Broker unreachable."

    # A secret field carrying a value fails closed.
    leaked = result.model_copy(
        update={
            "metadata": {
                "flow": "credential_collection",
                "fields": {
                    "api_key": {
                        "kind": "api_key",
                        "visibility": "secret",
                        "value_source": "user_input",
                        "value": "sk-secret-value",
                    }
                },
            }
        }
    )
    with pytest.raises(ValueError, match="Secret credential field"):
        build_credential_form_result_body(leaked)


def test_build_tool_setup_result_body_covers_all_variants_and_strips_bearer_id() -> None:
    variants = [
        ToolSetupResultV1(
            setup_request_id="setup_1",
            parent_task_id="task_1",
            status="completed",
            tool_id="cli:github",
            kind="sign_in",
            owner="person",
            source="task_request",
            attempt=1,
            account_label="octocat",
            needs_administrator=False,
            message="Signed in.",
            broker_session_id="ShouldNeverBeEmittedBearerId1234",
        ),
        ToolSetupResultV1(
            setup_request_id="setup_2",
            parent_task_id="task_1",
            status="completed",
            tool_id="http:portainer",
            kind="account_link",
            owner="team",
            source="person_action",
            attempt=2,
            needs_administrator=False,
            link_id="link_9",
            message="Linked.",
        ),
        ToolSetupResultV1(
            setup_request_id="setup_3",
            parent_task_id="task_1",
            status="unavailable",
            tool_id="cli:google",
            kind="team_sign_in_app",
            owner="team",
            source="task_request",
            attempt=0,
            needs_administrator=True,
            reason_code="administrator_required",
            message="An administrator must set up the team app.",
        ),
        ToolSetupResultV1(
            setup_request_id="setup_4",
            parent_task_id="task_1",
            status="completed",
            tool_id="http:gitea",
            kind="external_step",
            owner="person",
            source="person_action",
            attempt=1,
            needs_administrator=False,
            step_id="create_token",
            message="Marked done.",
        ),
    ]

    bodies = [build_tool_setup_result_body(item) for item in variants]

    assert bodies[0]["setup"] == {"type": "sign_in", "owner": "person"}
    assert "broker_session_id" not in bodies[0]
    assert bodies[1]["setup"] == {"type": "account_link", "owner": "team"}
    assert bodies[1]["link_id"] == "link_9"
    assert bodies[2]["setup"] == {"type": "team_sign_in_app", "owner": "team"}
    assert bodies[2]["needs_administrator"] is True
    assert bodies[3]["setup"] == {"type": "external_step", "owner": "person", "step_id": "create_token"}

    missing_step = variants[3].model_copy(update={"step_id": None})
    with pytest.raises(ValueError, match="step_id"):
        build_tool_setup_result_body(missing_step)


@pytest.mark.asyncio
async def test_gateway_direct_send_results_uses_per_lead_idempotency_and_no_outbox_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """C02 + #164: kept results publish directly via sign_durable_frame with per-lead Nats-Msg-Id and zero outbox rows."""

    clock = _FakeClock()
    stack = _setup_gateway_stack(tmp_path, clock)
    bridge = stack["bridge"]
    js = stack["js"]
    outbox_repo = stack["outbox_repo"]
    barrier_calls: list[str] = []

    async def _barrier() -> None:
        barrier_calls.append("called")

    monkeypatch.setattr(durable_outbox_mod, "before_send", _barrier)
    form_result = SecureCredentialCollectionResult(
        credential_request_id="form_164",
        parent_task_id="task_164",
        status="credential_stored",
        continue_task=True,
        credential_key="analytics.api_key",
        service_name="Analytics",
        metadata={"flow": "credential_collection"},
        message="Stored.",
    )
    setup_result = ToolSetupResultV1(
        setup_request_id="setup_164",
        parent_task_id="task_164",
        status="completed",
        tool_id="http:gitea",
        kind="external_step",
        owner="person",
        source="person_action",
        attempt=1,
        step_id="create_token",
        message="Done.",
    )

    r1 = await bridge.send_credential_form_result(
        GatewayCredentialFormResultDispatch(result=form_result, manager_id="lead_1")
    )
    r1_retry = await bridge.send_credential_form_result(
        GatewayCredentialFormResultDispatch(result=form_result, manager_id="lead_1")
    )
    r2 = await bridge.send_credential_form_result(
        GatewayCredentialFormResultDispatch(result=form_result, manager_id="lead_2")
    )
    s1 = await bridge.send_tool_setup_result(
        GatewayToolSetupResultDispatch(result=setup_result, manager_id="lead_1")
    )
    s2 = await bridge.send_tool_setup_result(
        GatewayToolSetupResultDispatch(result=setup_result, manager_id="lead_2")
    )

    assert len(barrier_calls) == 5
    assert all(res.published for res in (r1, r1_retry, r2, s1, s2))
    # Same lead reuses Nats-Msg-Id; replacement lead gets a distinct Nats-Msg-Id and fresh message_id.
    assert r1.idempotency_key == r1_retry.idempotency_key
    assert r1.idempotency_key != r2.idempotency_key
    assert r1.message_id != r2.message_id
    assert s1.idempotency_key != s2.idempotency_key
    assert s1.message_id != s2.message_id
    # C02: zero rows persisted in durable outbox, so no stale drainer row can flush to lead_1 after lead change.
    assert outbox_repo.count_pending(stack["outbox"].owner_scope) == 0

    # Verify every published wire frame validates cleanly against the v1 contract and trust store.
    assert len(js.published) == 5
    for idx, (target_lead, expected_kind) in enumerate(
        [
            ("lead_1", "credential.form.result"),
            ("lead_1", "credential.form.result"),
            ("lead_2", "credential.form.result"),
            ("lead_1", "tool.setup.result"),
            ("lead_2", "tool.setup.result"),
        ]
    ):
        subject, payload, headers = js.published[idx]
        frame = json.loads(payload.decode("utf-8"))
        assert headers[HEADER_KIND] == expected_kind
        assert headers[HEADER_ID] == frame["message_id"]
        assert headers[HEADER_MSG_ID] == frame["idempotency_key"]
        verified = verify_frame(
            payload,
            arrived_on=subject,
            headers=headers,
            receiver=Receiver(INSTALLATION, TEAM, "agent", target_lead, stack["lead_id"].runtime),
            trust=stack["trust"],
            now=clock.now,
            replay=lambda _key: None,
        )
        assert verified.frame.kind == expected_kind


@pytest.mark.asyncio
async def test_gateway_direct_send_failure_returns_unpublished_with_no_stale_outbox_row(tmp_path: Path) -> None:
    clock = _FakeClock()
    stack = _setup_gateway_stack(tmp_path, clock)
    bridge = stack["bridge"]

    async def _boom(*_args: Any, **_kwargs: Any) -> None:
        raise RuntimeError("nats down")

    stack["js"].publish = _boom  # type: ignore[method-assign]
    result = ToolSetupResultV1(
        setup_request_id="setup_down",
        parent_task_id="task_down",
        status="completed",
        tool_id="cli:github",
        kind="sign_in",
        owner="person",
        source="task_request",
        attempt=1,
        message="Done.",
    )

    outcome = await bridge.send_tool_setup_result(
        GatewayToolSetupResultDispatch(result=result, manager_id="lead_1")
    )

    assert outcome.published is False
    assert outcome.reason == "RuntimeError"
    assert stack["outbox_repo"].count_pending(stack["outbox"].owner_scope) == 0


@pytest.mark.asyncio
async def test_gateway_receives_credential_form_requests_with_template_variant_and_refuses_corrupt_blob(
    tmp_path: Path,
) -> None:
    clock = _FakeClock()
    stack = _setup_gateway_stack(tmp_path, clock)
    blob_store = _InMemoryBlobStore()
    _configure_bridge_resolvers(stack, blob_store=blob_store)
    delivery_ref = _add_session_and_request(stack, request_conversation_id=None)
    receiver = _make_edge_receiver(stack)
    authority = root_task_token(
        stack["gw_id"],
        team=TEAM,
        person_ref=PERSON_REF_ALICE,
        root_task_id="task_root_1",
        request_id="req_root_1",
        issued=clock.now,
    )
    owner = BlobOwner(request_id="req_root_1", person_ref=PERSON_REF_ALICE)
    template_data = {"fields": [{"name": "api_key", "kind": "api_key"}], "service": "Analytics"}
    blob_ref = await encode_template_variant_blob(blob_store, template_data, owner=owner)

    collect_req = SecureCredentialCollectionRequest(
        credential_request_id="form_collect_1",
        parent_task_id="task_root_1",
        service_name="Example Analytics",
        credential_key="example_analytics.api_key",
        display_name="Analytics Key",
        purpose="Read quarterly metrics.",
        store_target="sealbox",
        flow="credential_collection",
        signup_url="https://analytics.example.com/signup",
        expires_at=datetime(2026, 12, 2, 12, 0, 0, tzinfo=timezone.utc),
        fields=[
            SecureCredentialFieldSpec(
                name="api_key",
                kind="api_key",
                visibility="secret",
                value_source="user_input",
                required=True,
                form=CredentialFormFieldSpec(input_control="password", accept=["text/plain", ".key"]),
            )
        ],
        template_reference=CredentialTemplateReference(
            template_id="tpl_1",
            template_source="builtin",
            template_version=2,
        ),
        template_variant=CredentialTemplateVariant(
            template_id="tpl_var_1",
            base_template_id="tpl_1",
            template=template_data,
            augmentation_summary="Added token expiry hint.",
        ),
        save_template_variant_on_approval=True,
        user_approved=True,
        continue_task=True,
    )
    collect_body = build_credential_form_request_body(
        request=collect_req,
        root_task_id="task_root_1",
        delivery_ref=delivery_ref,
        template_variant_blob=blob_ref,
    )
    collect_frame = sign_durable_frame(
        identity=stack["lead_id"],
        kind="credential.form.request",
        team=TEAM,
        body=collect_body,
        audience={"installation": INSTALLATION, "team": TEAM, "target": "edge", "id": "web"},
        agent="lead",
        authority=authority,
        issued_at=clock.now,
    )
    msg = _FakeJetStreamMsg(subject=collect_frame.subject, data=collect_frame.frame_bytes, headers=collect_frame.headers)
    await receiver._handle_message(msg)
    assert msg.ack_calls == 1
    assert len(stack["unsolicited"]) == 1
    env = stack["unsolicited"][0]
    decoded = env.msg_content
    assert isinstance(decoded, SecureCredentialCollectionRequest)
    assert decoded.credential_request_id == "form_collect_1"
    assert decoded.flow == "credential_collection"
    assert decoded.store_target == "sealbox"
    assert decoded.save_template_variant_on_approval is True
    assert decoded.user_approved is True
    assert decoded.fields[0].form is not None
    assert decoded.fields[0].form.accept == ["text/plain", ".key"]
    assert decoded.template_variant is not None
    assert decoded.template_variant.template == template_data
    # C05: conversation_id falls back to session.conversation_id when request_record.conversation_id is None.
    assert env.msg_meta is not None
    assert env.msg_meta.conversation_id == "conv_alice"
    assert env.msg_meta.gateway_context is not None
    assert env.msg_meta.gateway_context.delivery_ref == delivery_ref
    assert env.msg_meta.gateway_context.canonical_user_id == USER_ALICE

    # SignupAutomationRequest encodes as manual_signup and decodes to SecureCredentialCollectionRequest(flow='manual_signup').
    signup_req = SignupAutomationRequest(
        signup_request_id="signup_1",
        parent_task_id="task_root_1",
        service_name="Acme",
        signup_url="https://acme.example.com/register",
        desired_username="team-acme",
        credential_key="acme.login",
        password_field_name="account_password",
        store_target="sealbox",
        automation_steps=["Open signup", "Confirm email"],
        user_approved=True,
    )
    signup_body = build_credential_form_request_body(
        request=signup_req,
        root_task_id="task_root_1",
        delivery_ref=delivery_ref,
    )
    signup_frame = sign_durable_frame(
        identity=stack["lead_id"],
        kind="credential.form.request",
        team=TEAM,
        body=signup_body,
        audience={"installation": INSTALLATION, "team": TEAM, "target": "edge", "id": "web"},
        agent="lead",
        authority=authority,
        issued_at=clock.now,
    )
    msg_signup = _FakeJetStreamMsg(subject=signup_frame.subject, data=signup_frame.frame_bytes, headers=signup_frame.headers)
    await receiver._handle_message(msg_signup)
    assert msg_signup.ack_calls == 1
    decoded_signup = stack["unsolicited"][-1].msg_content
    assert isinstance(decoded_signup, SecureCredentialCollectionRequest)
    assert decoded_signup.flow == "manual_signup"
    assert decoded_signup.fields[0].value == "team-acme"
    assert decoded_signup.fields[0].value_source == "user_or_agent_supplied_metadata"
    assert decoded_signup.fields[1].name == "account_password"
    assert decoded_signup.fields[1].value_source == "user_input"
    assert decoded_signup.automation_steps == ["Open signup", "Confirm email"]

    # Corrupt blob in UA1_BLOBS causes refusal (never accepted).
    blob_store._entries[blob_ref["sha256"]] = (b'{"tampered":true}', blob_store._entries[blob_ref["sha256"]][1])
    bad_req = collect_req.model_copy(update={"credential_request_id": "form_corrupt_1"})
    bad_body = build_credential_form_request_body(
        request=bad_req,
        root_task_id="task_root_1",
        delivery_ref=delivery_ref,
        template_variant_blob=blob_ref,
    )
    bad_frame = sign_durable_frame(
        identity=stack["lead_id"],
        kind="credential.form.request",
        team=TEAM,
        body=bad_body,
        audience={"installation": INSTALLATION, "team": TEAM, "target": "edge", "id": "web"},
        agent="lead",
        authority=authority,
        issued_at=clock.now,
    )
    msg_bad = _FakeJetStreamMsg(subject=bad_frame.subject, data=bad_frame.frame_bytes, headers=bad_frame.headers)
    await receiver._handle_message(msg_bad)
    assert msg_bad.ack_calls == 1
    assert len(stack["unsolicited"]) == 2
    refusals = [
        json.loads(payload.decode("utf-8"))
        for _subj, payload, hdrs in stack["js"].published
        if hdrs.get(HEADER_KIND) == "delivery.refused"
    ]
    assert len(refusals) == 1
    assert refusals[0]["body"]["refused_message_id"] == bad_frame.message_id
    assert refusals[0]["body"]["reason"] == "task_unknown"


@pytest.mark.asyncio
async def test_gateway_tool_setup_request_delegated_correlation_and_ended_root_guard(tmp_path: Path) -> None:
    """C05/C13: delegated tool.setup.request gets p1_setup:<task_id> without a root row, and keeps root correlation when one exists."""

    clock = _FakeClock()
    stack = _setup_gateway_stack(tmp_path, clock)
    _configure_bridge_resolvers(stack)
    # 1. Without a root RequestRecord, delegated tool.setup.request falls back to p1_setup:<task_id>
    #    with conversation_id from the session so ToolSetupHandoffs._admit_delegated_request admits it.
    stack["state_repo"].upsert_session(
        session_key="web:alice:standalone",
        channel_name="website",
        user_id=USER_ALICE,
        chat_id="web-chat",
        conversation_id="conv_standalone",
        last_task_id=None,
        manager_agent_id="lead",
        owner_canonical_user_id=USER_ALICE,
    )
    standalone_ref = stack["delivery_refs"].ref("web:alice:standalone")
    receiver = _make_edge_receiver(stack)
    standalone_authority = root_task_token(
        stack["gw_id"],
        team=TEAM,
        person_ref=PERSON_REF_ALICE,
        root_task_id="task_no_row_root",
        request_id="req_no_row_root",
        issued=clock.now,
    )
    req_standalone = ToolSetupRequestV1(
        setup_request_id="setup_del_0",
        parent_task_id="task_worker_standalone",
        tool_id="http:gitea",
        kind="external_step",
        owner="person",
        reason="Create a Gitea token for the standalone delegated worker.",
        step_id="create_token",
    )
    frame0 = sign_durable_frame(
        identity=stack["lead_id"],
        kind="tool.setup.request",
        team=TEAM,
        body=build_tool_setup_request_body(
            request=req_standalone,
            root_task_id="task_no_row_root",
            delivery_ref=standalone_ref,
        ),
        audience={"installation": INSTALLATION, "team": TEAM, "target": "edge", "id": "web"},
        agent="lead",
        authority=standalone_authority,
        issued_at=clock.now,
    )
    msg0 = _FakeJetStreamMsg(subject=frame0.subject, data=frame0.frame_bytes, headers=frame0.headers)
    await receiver._handle_message(msg0)
    assert msg0.ack_calls == 1
    env0 = stack["unsolicited"][-1]
    assert isinstance(env0.msg_content, ToolSetupRequestV1)
    assert env0.msg_meta is not None
    assert env0.msg_meta.msg_correlation_id == "p1_setup:task_worker_standalone"
    assert env0.msg_meta.conversation_id == "conv_standalone"

    # 2. With an active root RequestRecord and NO open reply wait for (corr_root_1, task_worker_9),
    #    delegated tool.setup.request gets p1_setup:task_worker_9 so ToolSetupHandoffs admits it (F2 / GEN-1).
    delivery_ref = _add_session_and_request(stack, request_conversation_id=None, request_status="running")
    authority = root_task_token(
        stack["gw_id"],
        team=TEAM,
        person_ref=PERSON_REF_ALICE,
        root_task_id="task_root_1",
        request_id="req_root_1",
        issued=clock.now,
    )

    req_delegated = ToolSetupRequestV1(
        setup_request_id="setup_del_1",
        parent_task_id="task_worker_9",
        tool_id="http:gitea",
        kind="external_step",
        owner="person",
        reason="Create a Gitea token for the delegated worker.",
        step_id="create_token",
    )
    body1 = build_tool_setup_request_body(
        request=req_delegated,
        root_task_id="task_root_1",
        delivery_ref=delivery_ref,
    )
    frame1 = sign_durable_frame(
        identity=stack["lead_id"],
        kind="tool.setup.request",
        team=TEAM,
        body=body1,
        audience={"installation": INSTALLATION, "team": TEAM, "target": "edge", "id": "web"},
        agent="lead",
        authority=authority,
        issued_at=clock.now,
    )
    msg1 = _FakeJetStreamMsg(subject=frame1.subject, data=frame1.frame_bytes, headers=frame1.headers)
    await receiver._handle_message(msg1)
    assert msg1.ack_calls == 1
    env1 = stack["unsolicited"][-1]
    assert isinstance(env1.msg_content, ToolSetupRequestV1)
    assert env1.msg_content.step_id == "create_token"
    assert env1.msg_meta is not None
    assert env1.msg_meta.msg_correlation_id == "p1_setup:task_worker_9"
    assert env1.msg_meta.conversation_id == "conv_alice"

    # 2b. When an active clarification reply wait exists specifically for (corr_root_1, task_worker_clarif),
    #     route directly to corr_root_1 so the open wait receives it (F2).
    req_clarif = req_delegated.model_copy(
        update={"setup_request_id": "setup_del_clarif", "parent_task_id": "task_worker_clarif"}
    )
    frame_clarif = sign_durable_frame(
        identity=stack["lead_id"],
        kind="tool.setup.request",
        team=TEAM,
        body=build_tool_setup_request_body(
            request=req_clarif,
            root_task_id="task_root_1",
            delivery_ref=delivery_ref,
        ),
        audience={"installation": INSTALLATION, "team": TEAM, "target": "edge", "id": "web"},
        agent="lead",
        authority=authority,
        issued_at=clock.now,
    )
    async with stack["manager_client"].response_channel("corr_root_1", task_id="task_worker_clarif") as q:
        msg_clarif = _FakeJetStreamMsg(
            subject=frame_clarif.subject,
            data=frame_clarif.frame_bytes,
            headers=frame_clarif.headers,
        )
        await receiver._handle_message(msg_clarif)
        assert msg_clarif.ack_calls == 1
        import asyncio

        queued = await asyncio.wait_for(q.get(), timeout=1.0)
        assert isinstance(queued.msg_content, ToolSetupRequestV1)
        assert queued.msg_content.setup_request_id == "setup_del_clarif"
        assert queued.msg_meta is not None
        assert queued.msg_meta.msg_correlation_id == "corr_root_1"

    # 2c. Once task_worker_clarif already opened a ToolSetupRecord bound to corr_root_1,
    #     a later setup page after the clarification wait closes reuses corr_root_1 so one
    #     task's setup pages never split across two correlations (and ToolSetupHandoffs
    #     rejects the late page under root_record's lineage instead of opening a new wait).
    from assistant_gateway.domain.request_state import ToolSetupRecord

    stack["state_repo"].record_tool_setup(
        ToolSetupRecord(
            setup_request_id="setup_del_clarif",
            parent_task_id="task_worker_clarif",
            person_id=USER_ALICE,
            tool_id="http:gitea",
            kind="external_step",
            owner_kind="person",
            session_key="website:web-chat:alice",
            conversation_id="conv_alice",
            correlation_id="corr_root_1",
            status="waiting",
            created_at=clock.now.isoformat(),
            step_id="create_token",
        )
    )
    req_clarif_late = req_delegated.model_copy(
        update={"setup_request_id": "setup_del_clarif_late", "parent_task_id": "task_worker_clarif"}
    )
    frame_clarif_late = sign_durable_frame(
        identity=stack["lead_id"],
        kind="tool.setup.request",
        team=TEAM,
        body=build_tool_setup_request_body(
            request=req_clarif_late,
            root_task_id="task_root_1",
            delivery_ref=delivery_ref,
        ),
        audience={"installation": INSTALLATION, "team": TEAM, "target": "edge", "id": "web"},
        agent="lead",
        authority=authority,
        issued_at=clock.now,
    )
    msg_clarif_late = _FakeJetStreamMsg(
        subject=frame_clarif_late.subject,
        data=frame_clarif_late.frame_bytes,
        headers=frame_clarif_late.headers,
    )
    await receiver._handle_message(msg_clarif_late)
    assert msg_clarif_late.ack_calls == 1
    env_clarif_late = stack["unsolicited"][-1]
    assert isinstance(env_clarif_late.msg_content, ToolSetupRequestV1)
    assert env_clarif_late.msg_content.setup_request_id == "setup_del_clarif_late"
    assert env_clarif_late.msg_meta is not None
    assert env_clarif_late.msg_meta.msg_correlation_id == "corr_root_1"

    # 2d. A transient storage error in list_tool_setups propagates for JetStream redelivery
    #     instead of falling open to a new p1_setup:<task_id> correlation (C18).
    orig_list_tool_setups = stack["state_repo"].list_tool_setups

    def _boom_list_tool_setups(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("sqlite busy")

    unsolicited_before_err = len(stack["unsolicited"])
    req_clarif_err = req_delegated.model_copy(
        update={"setup_request_id": "setup_del_clarif_err", "parent_task_id": "task_worker_clarif"}
    )
    frame_clarif_err = sign_durable_frame(
        identity=stack["lead_id"],
        kind="tool.setup.request",
        team=TEAM,
        body=build_tool_setup_request_body(
            request=req_clarif_err,
            root_task_id="task_root_1",
            delivery_ref=delivery_ref,
        ),
        audience={"installation": INSTALLATION, "team": TEAM, "target": "edge", "id": "web"},
        agent="lead",
        authority=authority,
        issued_at=clock.now,
    )
    msg_clarif_err = _FakeJetStreamMsg(
        subject=frame_clarif_err.subject,
        data=frame_clarif_err.frame_bytes,
        headers=frame_clarif_err.headers,
    )
    stack["state_repo"].list_tool_setups = _boom_list_tool_setups  # type: ignore[method-assign]
    try:
        with pytest.raises(RuntimeError, match="sqlite busy"):
            await receiver._handle_message(msg_clarif_err)
    finally:
        stack["state_repo"].list_tool_setups = orig_list_tool_setups  # type: ignore[method-assign]
    assert msg_clarif_err.ack_calls == 0
    assert msg_clarif_err.term_calls == 0
    assert len(stack["unsolicited"]) == unsolicited_before_err
    # Redelivery after the transient storage error clears delivers on corr_root_1 (no split).
    await receiver._handle_message(msg_clarif_err)
    assert msg_clarif_err.ack_calls == 1
    env_clarif_err = stack["unsolicited"][-1]
    assert isinstance(env_clarif_err.msg_content, ToolSetupRequestV1)
    assert env_clarif_err.msg_content.setup_request_id == "setup_del_clarif_err"
    assert env_clarif_err.msg_meta is not None
    assert env_clarif_err.msg_meta.msg_correlation_id == "corr_root_1"

    # 3. Once root request has ended, delegated tool.setup.request is refused immediately with task_closed (F4 / SEC-2).
    assert stack["request_service"].finish("corr_root_1") is True
    unsolicited_before = len(stack["unsolicited"])
    req_after_end = req_delegated.model_copy(update={"setup_request_id": "setup_del_2"})
    body2 = build_tool_setup_request_body(
        request=req_after_end,
        root_task_id="task_root_1",
        delivery_ref=delivery_ref,
    )
    frame2 = sign_durable_frame(
        identity=stack["lead_id"],
        kind="tool.setup.request",
        team=TEAM,
        body=body2,
        audience={"installation": INSTALLATION, "team": TEAM, "target": "edge", "id": "web"},
        agent="lead",
        authority=authority,
        issued_at=clock.now,
    )
    msg2 = _FakeJetStreamMsg(subject=frame2.subject, data=frame2.frame_bytes, headers=frame2.headers)
    await receiver._handle_message(msg2)
    assert msg2.ack_calls == 1
    assert len(stack["unsolicited"]) == unsolicited_before
    refusals = [
        json.loads(payload)
        for _subj, payload, _hdrs in stack["js"].published
        if json.loads(payload).get("kind") == "delivery.refused"
    ]
    assert any(
        ref["body"]["refused_kind"] == "tool.setup.request" and ref["body"]["reason"] == "task_closed"
        for ref in refusals
    )


@pytest.mark.asyncio
async def test_gateway_refuses_worker_host_forged_form_and_setup_requests(tmp_path: Path) -> None:
    """A3: worker_host cannot forge credential.form.request or tool.setup.request to the gateway."""

    clock = _FakeClock()
    stack = _setup_gateway_stack(tmp_path, clock)
    _configure_bridge_resolvers(stack)
    delivery_ref = _add_session_and_request(stack)
    worker_id = example_identity("worker-host-1", "test-worker-key-1", 3, {"researcher-2": "s-researcher-2-1"})
    receiver = _make_edge_receiver(stack)
    authority = root_task_token(
        stack["gw_id"],
        team=TEAM,
        person_ref=PERSON_REF_ALICE,
        root_task_id="task_root_1",
        request_id="req_root_1",
        issued=clock.now,
    )

    form_body = build_credential_form_request_body(
        request=SecureCredentialCollectionRequest(
            credential_request_id="form_forged",
            parent_task_id="task_root_1",
            service_name="Acme",
            credential_key="acme.key",
            purpose="Read data.",
            user_approved=True,
        ),
        root_task_id="task_root_1",
        delivery_ref=delivery_ref,
    )
    setup_body = build_tool_setup_request_body(
        request=ToolSetupRequestV1(
            setup_request_id="setup_forged",
            parent_task_id="task_root_1",
            tool_id="cli:github",
            kind="sign_in",
            owner="person",
            reason="Sign in to GitHub.",
        ),
        root_task_id="task_root_1",
        delivery_ref=delivery_ref,
    )

    for kind, body in (("credential.form.request", form_body), ("tool.setup.request", setup_body)):
        frame = sign_durable_frame(
            identity=worker_id,
            kind=kind,
            team=TEAM,
            body=body,
            audience={"installation": INSTALLATION, "team": TEAM, "target": "edge", "id": "web"},
            agent="researcher-2",
            authority=authority,
            issued_at=clock.now,
        )
        msg = _FakeJetStreamMsg(subject=frame.subject, data=frame.frame_bytes, headers=frame.headers)
        await receiver._handle_message(msg)
        assert msg.ack_calls == 0
    await receiver.stop(drain_holds=False)
    assert stack["unsolicited"] == []
    # Also verify direct bridge handler raises DeliveryRefused("not_holder") for worker_host (defense in depth).
    from custom_transport.protocol1.durable_receiver import DurableDelivery
    from storage.protocol1_replay_ledger import ReplayAdmission

    worker_frame = sign_durable_frame(
        identity=worker_id,
        kind="tool.setup.request",
        team=TEAM,
        body=setup_body,
        audience={"installation": INSTALLATION, "team": TEAM, "target": "edge", "id": "web"},
        agent="researcher-2",
        authority=authority,
        issued_at=clock.now,
    )
    # Build a synthetic verified frame (bypassing verify_frame's own host_role check) to test handler defense-in-depth.
    fake_verified = verify_frame(
        sign_durable_frame(
            identity=stack["lead_id"],
            kind="tool.setup.request",
            team=TEAM,
            body=setup_body,
            audience={"installation": INSTALLATION, "team": TEAM, "target": "edge", "id": "web"},
            agent="lead",
            authority=authority,
            issued_at=clock.now,
        ).frame_bytes,
        arrived_on=worker_frame.subject.replace("worker-host-1", "lead-host-1"),
        receiver=Receiver(INSTALLATION, TEAM, "edge", "web", stack["gw_id"].runtime),
        trust=stack["trust"],
        now=clock.now,
        replay=lambda _k: None,
    )
    from dataclasses import replace

    worker_cert = replace(fake_verified.certificate, roles=("worker_host",))
    worker_session = replace(fake_verified.session, agent_role="worker") if fake_verified.session else None
    spoofed = replace(fake_verified, certificate=worker_cert, session=worker_session)
    with pytest.raises(DeliveryRefused) as exc_info:
        await stack["bridge"].handle_edge_delivery(
            DurableDelivery(
                verified=spoofed,
                admission=ReplayAdmission.from_verified(f"gateway:{TEAM}", spoofed, now=clock.now),
                message=None,
                stored_at=clock.now,
                arrived_on=worker_frame.subject,
            )
        )
    assert exc_info.value.reason == "edge_not_allowed"


def test_credential_form_result_normalizes_broker_internal_sources_kinds_and_fallback_flows(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """C08: broker-emitted value_source values, legacy field kinds, and manual_signup fallback flows encode cleanly."""

    caplog.set_level(logging.WARNING)
    result = SecureCredentialCollectionResult(
        credential_request_id="form_preserved_1",
        status="credential_stored",
        credential_key="service.creds",
        service_name="Acme",
        parent_task_id="task_preserved_1",
        broker_session_id="broker_session_preserved_1234",
        metadata={
            "flow": "signup_manual_fallback",
            "purpose": "Updated existing credential.",
            "fields": {
                "preserved_secret": {
                    "kind": "password",
                    "visibility": "secret",
                    "value_source": "existing_source",
                    "secret": True,
                },
                "captured_token": {
                    "kind": "api_key",
                    "visibility": "secret",
                    "value_source": "agent_file_capture",
                    "secret": True,
                },
                "fallback_secret": {
                    "kind": "legacy_secret_kind",
                    "visibility": "secret",
                    "value_source": "store_generated_or_user_submitted_secret",
                    "secret": True,
                },
                "preserved_username": {
                    "kind": "legacy_visible_kind",
                    "visibility": "metadata_visible",
                    "value_source": "existing_source",
                    "secret": False,
                    "value": "alice@example.com",
                },
            },
        },
        continue_task=True,
    )
    body = build_credential_form_result_body(result)
    assert body["flow"] == "manual_signup"
    fields_by_name = {f["name"]: f for f in body["credential"]["fields"]}
    assert fields_by_name["preserved_secret"] == {
        "name": "preserved_secret",
        "kind": "password",
        "visibility": "secret",
        "value_source": "user_input",
    }
    assert fields_by_name["captured_token"] == {
        "name": "captured_token",
        "kind": "api_key",
        "visibility": "secret",
        "value_source": "user_input",
    }
    assert fields_by_name["fallback_secret"] == {
        "name": "fallback_secret",
        "kind": "secret",
        "visibility": "secret",
        "value_source": "user_input",
    }
    assert fields_by_name["preserved_username"] == {
        "name": "preserved_username",
        "kind": "custom",
        "visibility": "metadata_visible",
        "value_source": "user_or_agent_supplied_metadata",
        "value": "alice@example.com",
    }
    assert "event=gateway_protocol1_credential_result_source_normalized" in caplog.text
    assert "event=gateway_protocol1_credential_result_kind_normalized" in caplog.text

    # Also verify manual_signup_fallback maps to manual_signup and the whole frame validates against the v1 schema.
    result_fallback = result.model_copy(
        update={"metadata": {**result.metadata, "flow": "manual_signup_fallback"}}
    )
    body_fallback = build_credential_form_result_body(result_fallback)
    assert body_fallback["flow"] == "manual_signup"
    clock = _FakeClock()
    stack = _setup_gateway_stack(tmp_path, clock)
    signed = sign_durable_frame(
        identity=stack["gw_id"],
        kind="credential.form.result",
        team=TEAM,
        body=body_fallback,
        audience={"installation": INSTALLATION, "team": TEAM, "target": "agent", "id": "lead_1"},
        issued_at=clock.now,
    )
    verified = verify_frame(
        signed.frame_bytes,
        arrived_on=signed.subject,
        headers=signed.headers,
        receiver=Receiver(INSTALLATION, TEAM, "agent", "lead_1", stack["lead_id"].runtime),
        trust=stack["trust"],
        now=clock.now,
        replay=lambda _k: None,
    )
    assert verified.frame.kind == "credential.form.result"

    # Strict fail-closed rejection of secret field carrying a value still holds with normalized source/kind.
    leaked = result.model_copy(
        update={
            "metadata": {
                "flow": "credential_collection",
                "fields": {
                    "preserved_secret": {
                        "kind": "legacy_secret_kind",
                        "visibility": "secret",
                        "value_source": "existing_source",
                        "secret": True,
                        "value": "never-on-wire",
                    }
                },
            }
        }
    )
    with pytest.raises(ValueError, match="must not carry a value"):
        build_credential_form_result_body(leaked)


def test_builtin_credential_templates_all_roundtrip_on_protocol1(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """F1 / DI-1: every shipped builtin credential template (including SSH public_key templates) round-trips cleanly."""

    from custom_agents.protocol1_work import decode_credential_form_result_envelope
    from secure_tool_broker.credential_templates import (
        load_credential_templates,
        render_credential_template_request,
    )

    templates = load_credential_templates()
    assert len(templates) >= 14
    assert "ssh_private_key" in templates
    assert "ssh_host_bootstrap" in templates

    clock = _FakeClock()
    stack = _setup_gateway_stack(tmp_path, clock)
    delivery_ref = _add_session_and_request(stack)
    authority = root_task_token(
        stack["gw_id"],
        team=TEAM,
        person_ref=PERSON_REF_ALICE,
        root_task_id="task_root_1",
        request_id="req_root_1",
        issued=clock.now,
    )

    for idx, template_id in enumerate(sorted(templates)):
        rendered = render_credential_template_request(
            {
                "template_id": template_id,
                "service_name": f"Service {idx}",
                "credential_key": f"svc_{idx}.cred",
                "parent_task_id": "task_root_1",
                "purpose": f"Round-trip {template_id}",
                "user_approved": True,
                "context": {"host": "box.example.com", "username": "alice"},
            }
        )
        assert rendered.status == "success", f"{template_id}: {rendered.error}"
        req_payload = dict(rendered.content["request"])
        req_payload["credential_request_id"] = req_payload.get("credential_request_id") or f"cred_tpl_{idx}"
        req_payload["parent_task_id"] = req_payload.get("parent_task_id") or "task_root_1"
        request = SecureCredentialCollectionRequest.model_validate(req_payload)
        body = build_credential_form_request_body(
            request=request,
            root_task_id="task_root_1",
            delivery_ref=delivery_ref,
        )
        signed = sign_durable_frame(
            identity=stack["lead_id"],
            kind="credential.form.request",
            team=TEAM,
            body=body,
            audience={"installation": INSTALLATION, "team": TEAM, "target": "edge", "id": "web"},
            agent="lead",
            authority=authority,
            issued_at=clock.now,
        )
        verified = verify_frame(
            signed.frame_bytes,
            arrived_on=signed.subject,
            headers=signed.headers,
            receiver=Receiver(INSTALLATION, TEAM, "edge", "web", stack["gw_id"].runtime),
            trust=stack["trust"],
            now=clock.now,
            replay=lambda _k: None,
        )
        assert verified.frame.kind == "credential.form.request"

    # Verify ssh_private_key result preserves kind='public_key' without normalization warning.
    caplog.set_level(logging.WARNING)
    ssh_result = SecureCredentialCollectionResult(
        credential_request_id="form_ssh_1",
        status="credential_stored",
        credential_key="ssh_box.key",
        service_name="SSH Box",
        parent_task_id="task_root_1",
        continue_task=True,
        metadata={
            "flow": "credential_collection",
            "fields": {
                "ssh_private_key": {
                    "kind": "credential_file",
                    "visibility": "secret",
                    "value_source": "user_input",
                    "secret": True,
                },
                "ssh_public_key": {
                    "kind": "public_key",
                    "visibility": "metadata_visible",
                    "value_source": "user_or_agent_supplied_metadata",
                    "secret": False,
                    "value": "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAITestKey alice@example.com",
                },
            },
        },
    )
    res_body = build_credential_form_result_body(ssh_result, delivery_ref=delivery_ref)
    by_name = {f["name"]: f for f in res_body["credential"]["fields"]}
    assert by_name["ssh_public_key"]["kind"] == "public_key"
    assert by_name["ssh_public_key"]["visibility"] == "metadata_visible"
    assert by_name["ssh_public_key"]["value"].startswith("ssh-ed25519 ")
    assert "event=gateway_protocol1_credential_result_kind_normalized" not in caplog.text

    res_signed = sign_durable_frame(
        identity=stack["gw_id"],
        kind="credential.form.result",
        team=TEAM,
        body=res_body,
        audience={"installation": INSTALLATION, "team": TEAM, "target": "agent", "id": "lead"},
        issued_at=clock.now,
    )
    res_verified = verify_frame(
        res_signed.frame_bytes,
        arrived_on=res_signed.subject,
        headers=res_signed.headers,
        receiver=Receiver(INSTALLATION, TEAM, "agent", "lead", stack["lead_id"].runtime, agent_role="lead"),
        trust=stack["trust"],
        now=clock.now,
        replay=lambda _k: None,
    )
    decoded_res = decode_credential_form_result_envelope(res_verified, receiver_agent_id="lead")
    assert decoded_res.envelope.msg_content.metadata["fields"]["ssh_public_key"]["kind"] == "public_key"


def test_credential_form_result_fail_closed_field_visibility() -> None:
    """F10 / SEC-3: missing or unrecognized visibility fails closed and refuses carrying values on the wire."""

    base = SecureCredentialCollectionResult(
        credential_request_id="form_vis_1",
        status="credential_stored",
        credential_key="svc.key",
        service_name="Svc",
        parent_task_id="task_1",
        continue_task=True,
    )
    for bad_fields in (
        {"unclassified_token": {"value": "sk-live-secret-12345"}},
        {"sensitive_custom": {"kind": "custom", "visibility": "sensitive", "value": "sk-sensitive-67890"}},
        {"secret_flagged": {"kind": "username", "visibility": "metadata_visible", "secret": True, "value": "secret-val"}},
        {"secret_kind_visible": {"kind": "api_key", "visibility": "metadata_visible", "value": "sk-api-key"}},
    ):
        candidate = base.model_copy(update={"metadata": {"flow": "credential_collection", "fields": bad_fields}})
        with pytest.raises(ValueError, match="must not carry a value"):
            build_credential_form_result_body(candidate)

    # Unclassified field WITHOUT a value encodes safely as secret (fail-closed).
    no_val = base.model_copy(
        update={
            "metadata": {
                "flow": "credential_collection",
                "fields": {"opaque_field": {"kind": "custom"}},
            }
        }
    )
    body = build_credential_form_result_body(no_val)
    assert body["credential"]["fields"] == [
        {
            "name": "opaque_field",
            "kind": "custom",
            "visibility": "secret",
            "value_source": "user_input",
        }
    ]


@pytest.mark.asyncio
async def test_gateway_sibling_root_task_hijacking_refused(tmp_path: Path) -> None:
    """F3 / SEC-1: an authority token for one root task cannot hijack a sibling root task via task_id != root_task_id."""

    clock = _FakeClock()
    stack = _setup_gateway_stack(tmp_path, clock)
    _configure_bridge_resolvers(stack)
    _add_session_and_request(
        stack,
        session_key="web:alice:tab1",
        conversation_id="conv_tab1",
        correlation_id="corr_root_tab1",
        task_id="task_root_tab1",
        request_status="running",
    )
    sibling_ref = _add_session_and_request(
        stack,
        session_key="web:alice:tab2",
        conversation_id="conv_tab2",
        correlation_id="corr_live_sibling",
        task_id="task_live_sibling",
        request_status="running",
    )
    receiver = _make_edge_receiver(stack)
    tab1_authority = root_task_token(
        stack["gw_id"],
        team=TEAM,
        person_ref=PERSON_REF_ALICE,
        root_task_id="task_root_tab1",
        request_id="req_tab1",
        issued=clock.now,
    )

    form_body = build_credential_form_request_body(
        request=SecureCredentialCollectionRequest(
            credential_request_id="form_hijack_1",
            parent_task_id="task_live_sibling",
            service_name="Acme",
            credential_key="acme.key",
            purpose="Hijack attempt.",
            user_approved=True,
        ),
        root_task_id="task_root_tab1",
        delivery_ref=sibling_ref,
    )
    setup_body = build_tool_setup_request_body(
        request=ToolSetupRequestV1(
            setup_request_id="setup_hijack_1",
            parent_task_id="task_live_sibling",
            tool_id="cli:github",
            kind="sign_in",
            owner="person",
            reason="Hijack attempt.",
        ),
        root_task_id="task_root_tab1",
        delivery_ref=sibling_ref,
    )

    for kind, body in (("credential.form.request", form_body), ("tool.setup.request", setup_body)):
        frame = sign_durable_frame(
            identity=stack["lead_id"],
            kind=kind,
            team=TEAM,
            body=body,
            audience={"installation": INSTALLATION, "team": TEAM, "target": "edge", "id": "web"},
            agent="lead",
            authority=tab1_authority,
            issued_at=clock.now,
        )
        msg = _FakeJetStreamMsg(subject=frame.subject, data=frame.frame_bytes, headers=frame.headers)
        await receiver._handle_message(msg)
        assert msg.ack_calls == 1

    await receiver.stop(drain_holds=False)
    assert stack["unsolicited"] == []
    refusals = [
        json.loads(payload)["body"]
        for _subj, payload, _hdrs in stack["js"].published
        if json.loads(payload).get("kind") == "delivery.refused"
    ]
    assert len(refusals) == 2
    assert all(ref["reason"] == "not_holder" for ref in refusals)


@pytest.mark.asyncio
async def test_gateway_ended_run_state_none_root_task_cannot_be_revived(tmp_path: Path) -> None:
    """F4 / SEC-2: ended run_state=None root tasks are refused with task_closed and SecureResultPublisher never revives them."""

    from assistant_gateway.application.secure_results import (
        GatewayCredentialWorkflowSettings,
        SecureResultPublisher,
        SendOutcome,
    )
    from assistant_gateway.application.request_service import request_task_ended

    clock = _FakeClock()
    stack = _setup_gateway_stack(tmp_path, clock)
    _configure_bridge_resolvers(stack)
    # Create an ended run_state=None request (e.g., automated_submission or pre-run-state row).
    stack["state_repo"].upsert_session(
        session_key="web:alice:auto",
        channel_name="website",
        user_id=USER_ALICE,
        chat_id="web-chat",
        conversation_id="conv_auto",
        last_task_id="task_auto_ended",
        manager_agent_id="lead",
        owner_canonical_user_id=USER_ALICE,
    )
    stack["request_service"].record(
        correlation_id="corr_auto_ended",
        session_key="web:alice:auto",
        request_kind="automated",
        request_text="Scheduled check",
        conversation_id="conv_auto",
        followup_to_task_id=None,
        status="completed",
        owner_canonical_user_id=USER_ALICE,
        active_task_id="task_auto_ended",
        run_state=None,
    )
    ended_before = stack["request_service"].get("corr_auto_ended")
    assert ended_before is not None and request_task_ended(ended_before) is True

    # 1. Gateway edge receiver refuses both tool.setup.request and credential.form.request with task_closed.
    auto_ref = stack["delivery_refs"].ref("web:alice:auto")
    receiver = _make_edge_receiver(stack)
    auto_authority = root_task_token(
        stack["gw_id"],
        team=TEAM,
        person_ref=PERSON_REF_ALICE,
        root_task_id="task_auto_ended",
        request_id="req_auto_ended",
        issued=clock.now,
    )
    for kind, body in (
        (
            "tool.setup.request",
            build_tool_setup_request_body(
                request=ToolSetupRequestV1(
                    setup_request_id="setup_revive_1",
                    parent_task_id="task_auto_ended",
                    tool_id="cli:github",
                    kind="sign_in",
                    owner="person",
                    reason="Should fail closed.",
                ),
                root_task_id="task_auto_ended",
                delivery_ref=auto_ref,
            ),
        ),
        (
            "credential.form.request",
            build_credential_form_request_body(
                request=SecureCredentialCollectionRequest(
                    credential_request_id="form_revive_1",
                    parent_task_id="task_auto_ended",
                    service_name="Acme",
                    credential_key="acme.key",
                    purpose="Should fail closed.",
                    user_approved=True,
                ),
                root_task_id="task_auto_ended",
                delivery_ref=auto_ref,
            ),
        ),
    ):
        frame = sign_durable_frame(
            identity=stack["lead_id"],
            kind=kind,
            team=TEAM,
            body=body,
            audience={"installation": INSTALLATION, "team": TEAM, "target": "edge", "id": "web"},
            agent="lead",
            authority=auto_authority,
            issued_at=clock.now,
        )
        msg = _FakeJetStreamMsg(subject=frame.subject, data=frame.frame_bytes, headers=frame.headers)
        await receiver._handle_message(msg)
        assert msg.ack_calls == 1
    await receiver.stop(drain_holds=False)
    assert stack["unsolicited"] == []
    closed_refusals = [
        json.loads(payload)["body"]
        for _subj, payload, _hdrs in stack["js"].published
        if json.loads(payload).get("kind") == "delivery.refused"
    ]
    assert len(closed_refusals) == 2
    assert all(ref["reason"] == "task_closed" for ref in closed_refusals)

    # 2. Defense in depth: SecureResultPublisher.publish never overwrites an ended RequestRecord status.
    await stack["manager_client"].set_lead("lead", source="test")
    publisher = SecureResultPublisher(
        settings=GatewayCredentialWorkflowSettings(
            gateway_instance_name="gateway-1",
            user_display_name="Gateway",
            assistant_display_name="Assistant",
            team_id=TEAM,
            response_route="gateway",
            request_timezone="UTC",
        ),
        manager_client=stack["manager_client"],
        request_service=stack["request_service"],
        protocol1_work=stack["bridge"],
    )
    session = stack["state_repo"].get_session("web:alice:auto")
    assert session is not None
    outcome = await publisher.publish(
        ToolSetupResultV1(
            setup_request_id="setup_revive_refusal",
            status="unavailable",
            parent_task_id="task_auto_ended",
            tool_id="cli:github",
            kind="sign_in",
            owner="person",
            reason_code="tool_setup_chat_not_waiting",
            message="Chat no longer waiting.",
        ),
        session=session,
        correlation_id="corr_auto_ended",
        conversation_id="conv_auto",
        request_kind="tool_setup",
        request_text="Refusal",
        parent_task_id="task_auto_ended",
    )
    assert outcome is SendOutcome.SENT
    after_publish = stack["request_service"].get("corr_auto_ended")
    assert after_publish is not None
    assert after_publish.status == "completed"
    assert request_task_ended(after_publish) is True


@pytest.mark.asyncio
async def test_gateway_escalated_tool_setup_admitted_by_real_handoffs_and_sibling_shared(
    tmp_path: Path,
) -> None:
    """F2 / GEN-1 integration: escalated tool.setup.request under active Web Chat root opens in real ToolSetupHandoffs."""

    from types import SimpleNamespace
    from assistant_gateway.application.credential_handoff import ToolSetupHandoffs
    from assistant_gateway.application.gateway_application import GatewayApplicationResponse
    from assistant_gateway.application.transcript_service import GatewayTranscriptService
    from assistant_gateway.application.transient_presentation import GatewayTransientAction

    clock = _FakeClock()
    stack = _setup_gateway_stack(tmp_path, clock)
    _configure_bridge_resolvers(stack)
    delivery_ref = _add_session_and_request(
        stack,
        session_key="website:web-chat:alice-tab-1",
        conversation_id="conv_alice",
        correlation_id="corr_root_active",
        task_id="task_root_active",
        request_status="running",
    )
    opened_requests: list[tuple[str, str]] = []

    async def _fake_start(*, request_content, request_envelope, correlation_id, conversation_id, session_key):
        del request_envelope, session_key
        opened_requests.append((request_content.setup_request_id, correlation_id))
        # Mirror real GatewayToolSetups.start updating active_task_id on the delegated wait record.
        stack["request_service"].update_coordination(
            correlation_id,
            status="waiting_for_credential_result",
            active_task_id=request_content.parent_task_id,
        )
        return GatewayApplicationResponse(
            text="Please finish setup.",
            conversation_id=conversation_id,
            message_type="tool_setup",
            transient_action=GatewayTransientAction(
                kind="tool_setup",
                label="Open setup",
                description="Finish tool setup in the browser.",
                url=f"https://broker.local/setup/{request_content.setup_request_id}",
                expires_at_utc="2026-10-22T06:00:00+00:00",
            ),
        )

    fake_tool_setups = SimpleNamespace(
        start=_fake_start,
        is_new_sibling_page=lambda _req: True,
        latest_record=lambda _req_id: None,
    )
    fake_workflow = SimpleNamespace(
        is_manager_sender=lambda _env: True,
        tool_setups=fake_tool_setups,
    )
    transcript = GatewayTranscriptService(
        repository=stack["state_repo"],
        unit_of_work_factory=stack["state_repo"],
        session_repository=stack["state_repo"],
        id_generator=SimpleNamespace(new_transcript_message_id=lambda: f"msg_{len(opened_requests)}"),  # type: ignore[arg-type]
    )
    handoffs = ToolSetupHandoffs(
        sessions=stack["state_repo"],
        requests=stack["request_service"],
        transcript=transcript,
        workflow=fake_workflow,  # type: ignore[arg-type]
        delivery_refs=stack["delivery_refs"],
    )

    # Wire manager_client's unsolicited handler directly to real ToolSetupHandoffs.try_present!
    handoff_results: list[bool] = []

    async def _on_unsolicited(env: Any) -> None:
        handoff_results.append(await handoffs.try_present(env))

    stack["manager_client"]._on_unsolicited = _on_unsolicited
    receiver = _make_edge_receiver(stack)
    authority = root_task_token(
        stack["gw_id"],
        team=TEAM,
        person_ref=PERSON_REF_ALICE,
        root_task_id="task_root_active",
        request_id="req_root_active",
        issued=clock.now,
    )

    # Active root chat wait is open on (corr_root_active, task_root_active).
    async with stack["manager_client"].response_channel("corr_root_active", task_id="task_root_active"):
        for req_id, tool_id in (("setup_esc_1", "cli:github"), ("setup_esc_2", "http:gitea")):
            req = ToolSetupRequestV1(
                setup_request_id=req_id,
                parent_task_id="task_escalated_1",
                tool_id=tool_id,
                kind="sign_in" if tool_id == "cli:github" else "external_step",
                owner="person",
                reason=f"Setup {tool_id} for escalated subtask.",
                step_id=None if tool_id == "cli:github" else "create_token",
            )
            frame = sign_durable_frame(
                identity=stack["lead_id"],
                kind="tool.setup.request",
                team=TEAM,
                body=build_tool_setup_request_body(
                    request=req,
                    root_task_id="task_root_active",
                    delivery_ref=delivery_ref,
                ),
                audience={"installation": INSTALLATION, "team": TEAM, "target": "edge", "id": "web"},
                agent="lead",
                authority=authority,
                issued_at=clock.now,
            )
            msg = _FakeJetStreamMsg(subject=frame.subject, data=frame.frame_bytes, headers=frame.headers)
            await receiver._handle_message(msg)
            assert msg.ack_calls == 1

    assert handoff_results == [True, True]
    assert opened_requests == [
        ("setup_esc_1", "p1_setup:task_escalated_1"),
        ("setup_esc_2", "p1_setup:task_escalated_1"),
    ]


@pytest.mark.asyncio
async def test_gateway_result_frames_populate_delivery_ref_for_f9_deletion(tmp_path: Path) -> None:
    """F12 / SEC-5: credential.form.result and tool.setup.result carry optional delivery_ref for F9 DLQ cleanup."""

    from assistant_gateway.application.secure_results import (
        GatewayCredentialWorkflowSettings,
        SecureResultPublisher,
        SendOutcome,
    )
    from custom_agents.protocol1_work import (
        decode_credential_form_result_envelope,
        decode_tool_setup_result_envelope,
    )
    from custom_transport.protocol1.dead_letters import raw_copy_names_person

    clock = _FakeClock()
    stack = _setup_gateway_stack(tmp_path, clock)
    _configure_bridge_resolvers(stack)
    alice_ref = _add_session_and_request(stack, session_key="web:alice:dlq", conversation_id="conv_dlq")
    bob_ref = stack["delivery_refs"].ref("web:bob:other")
    await stack["manager_client"].set_lead("lead", source="test")

    publisher = SecureResultPublisher(
        settings=GatewayCredentialWorkflowSettings(
            gateway_instance_name="gateway-1",
            user_display_name="Gateway",
            assistant_display_name="Assistant",
            team_id=TEAM,
            response_route="gateway",
            request_timezone="UTC",
        ),
        manager_client=stack["manager_client"],
        request_service=stack["request_service"],
        protocol1_work=stack["bridge"],
    )
    session = stack["state_repo"].get_session("web:alice:dlq")
    assert session is not None

    out1 = await publisher.publish(
        SecureCredentialCollectionResult(
            credential_request_id="form_f12_1",
            status="credential_stored",
            credential_key="example.api",
            service_name="Example",
            parent_task_id="task_root_1",
            continue_task=True,
            metadata={
                "flow": "credential_collection",
                "fields": {
                    "email": {
                        "kind": "email",
                        "visibility": "metadata_visible",
                        "value_source": "user_input",
                        "secret": False,
                        "value": "alice.private@example.com",
                    }
                },
            },
        ),
        session=session,
        correlation_id="corr_root_1",
        conversation_id="conv_dlq",
        request_kind="credential_collection",
        request_text="Collect",
        parent_task_id="task_root_1",
    )
    out2 = await publisher.publish(
        ToolSetupResultV1(
            setup_request_id="setup_f12_1",
            status="completed",
            parent_task_id="task_root_1",
            tool_id="cli:github",
            kind="sign_in",
            owner="person",
            account_label="alice.private@example.com",
        ),
        session=session,
        correlation_id="corr_root_1",
        conversation_id="conv_dlq",
        request_kind="tool_setup",
        request_text="Setup",
        parent_task_id="task_root_1",
    )
    assert out1 is SendOutcome.SENT and out2 is SendOutcome.SENT
    published_frames = [
        (subj, payload, hdrs)
        for subj, payload, hdrs in stack["js"].published
        if json.loads(payload).get("kind") in {"credential.form.result", "tool.setup.result"}
    ]
    assert len(published_frames) == 2

    for subj, raw_bytes, hdrs in published_frames:
        doc = json.loads(raw_bytes)
        assert doc["body"]["delivery_ref"] == alice_ref
        # F9 dead-letter matching succeeds using ONLY delivery_refs (authority is absent on results).
        assert raw_copy_names_person(raw_bytes, delivery_refs=(alice_ref,)) is True
        assert raw_copy_names_person(raw_bytes, delivery_refs=(bob_ref,)) is False

        verified = verify_frame(
            raw_bytes,
            arrived_on=subj,
            headers=hdrs,
            receiver=Receiver(INSTALLATION, TEAM, "agent", "lead", stack["lead_id"].runtime, agent_role="lead"),
            trust=stack["trust"],
            now=clock.now,
            replay=lambda _k: None,
        )
        # Agent-side decoders ignore delivery_ref and keep GatewayContext free of chat/delivery_ref fields.
        if doc["kind"] == "credential.form.result":
            dec = decode_credential_form_result_envelope(verified, receiver_agent_id="lead")
        else:
            dec = decode_tool_setup_result_envelope(verified, receiver_agent_id="lead")
        assert dec.envelope.msg_meta.gateway_context.delivery_ref is None
