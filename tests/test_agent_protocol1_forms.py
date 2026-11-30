"""Unit tests for agent protocol 1 credential.form.* and tool.setup.* codecs, bridge, and outbox expiry."""

from __future__ import annotations

import asyncio
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from assistant_gateway.protocol1_work import (
    build_credential_form_result_body,
    build_tool_setup_result_body,
)
from custom_agents.protocol1_work import (
    AgentProtocol1WorkBridge,
    DecodedProtocol1CredentialFormResult,
    DecodedProtocol1ToolSetupResult,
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
from custom_transport.protocol1.durable_outbox import Protocol1DurableOutbox, sign_durable_frame
from storage.config import SqliteStorageSettings, StorageSettings
from storage.protocol1_durable_repository import Protocol1DurableOutboxRepository
from storage.protocol1_replay_ledger import Protocol1ReplayLedger, ReplayAdmission, ReplayStatus
from tests.test_protocol1_durable_receiver import (
    INSTALLATION,
    TEAM,
    _BindOnlyFakeJetStream,
    _FakeClock,
    _FakeJetStreamMsg,
    _build_trust_and_hosts,
)
from custom_transport.protocol1.blobs import BlobOwner, sha256_unpadded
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
DELIVERY_REF = "dr_Wm9vbVJvb21XZWJDaGF0"


def _build_agent_bridge(
    tmp_path: Path,
    clock: _FakeClock,
    *,
    blob_store: Any = None,
) -> dict[str, Any]:
    trust, gw_id, lead_id, _nc, gw_live, lead_live = _build_trust_and_hosts(tmp_path, clock, partition_count=8)
    settings = StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "agent.db")))
    outbox_repo = Protocol1DurableOutboxRepository(settings)
    replay_ledger = Protocol1ReplayLedger(settings, receiver_scope=f"lead:{TEAM}")
    js = _BindOnlyFakeJetStream()
    outbox = Protocol1DurableOutbox(
        outbox_repo,
        js,
        owner_scope=f"host:{TEAM}:{lead_id.runtime}",
        identity_provider=lambda: lead_id,
        clock=lambda: clock.now,
    )
    admitted_forms: list[DecodedProtocol1CredentialFormResult] = []
    admitted_setups: list[DecodedProtocol1ToolSetupResult] = []

    async def _on_task_request(_decoded: Any, _adm: ReplayAdmission) -> ReplayStatus:
        return ReplayStatus.NEW

    async def _on_form_result(
        decoded: DecodedProtocol1CredentialFormResult,
        adm: ReplayAdmission,
    ) -> ReplayStatus:
        status = replay_ledger.record_standalone(adm)
        if status is ReplayStatus.NEW:
            admitted_forms.append(decoded)
        return status

    async def _on_setup_result(
        decoded: DecodedProtocol1ToolSetupResult,
        adm: ReplayAdmission,
    ) -> ReplayStatus:
        status = replay_ledger.record_standalone(adm)
        if status is ReplayStatus.NEW:
            admitted_setups.append(decoded)
        return status

    bridge = AgentProtocol1WorkBridge(
        team_id=TEAM,
        agent_id="lead",
        outbox=outbox,
        replay_ledger=replay_ledger,
        identity_provider=lambda: lead_id,
        on_task_request=_on_task_request,
        on_credential_form_result=_on_form_result,
        on_tool_setup_result=_on_setup_result,
        blob_store=blob_store,
        clock=lambda: clock.now,
    )
    return {
        "trust": trust,
        "gw_id": gw_id,
        "lead_id": lead_id,
        "gw_live": gw_live,
        "lead_live": lead_live,
        "settings": settings,
        "outbox_repo": outbox_repo,
        "outbox": outbox,
        "replay_ledger": replay_ledger,
        "js": js,
        "bridge": bridge,
        "admitted_forms": admitted_forms,
        "admitted_setups": admitted_setups,
    }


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
    authority = root_task_token(
        env["gw_id"],
        team=TEAM,
        person_ref=PERSON_REF_ALICE,
        root_task_id="task_root_1",
        request_id="req_root_1",
        issued=clock.now,
    )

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
    from custom_transport.protocol1.durable_receiver import DeliveryRefused, DurableDelivery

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
    authority = root_task_token(
        env["gw_id"],
        team=TEAM,
        person_ref=PERSON_REF_ALICE,
        root_task_id="task_exp_1",
        request_id="req_exp_1",
        issued=clock.now,
    )

    notes: list[tuple[str, str, dict[str, Any]]] = []
    applied_results: list[ToolSetupResultV1] = []

    class _FakeTaskManager:
        def get_task_info(self, task_id: str) -> Any:
            return SimpleNamespace(task=SimpleNamespace(task_id=task_id), header=None, meta=None)

        def log_agent_note(self, task_id: str, note: str, *, details: dict[str, Any]) -> None:
            notes.append((task_id, note, details))

    fake_agent = SimpleNamespace(id="lead", task_manager=_FakeTaskManager())

    import custom_agents.tool_setup_run_runtime as setup_rt

    async def _fake_apply(_agent: Any, result: ToolSetupResultV1) -> Any:
        applied_results.append(result)
        return setup_rt.AppliedPageResult(setup_rt.PageResultOutcome.APPLIED, None)

    async def _fake_continue(*_args: Any, **_kwargs: Any) -> None:
        return None

    monkeypatch.setattr(setup_rt, "apply_page_result", _fake_apply)
    monkeypatch.setattr(setup_rt, "continue_after_page_result", _fake_continue)

    form_entry = outbox.enqueue(
        kind="credential.form.request",
        team=TEAM,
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
        audience={"installation": INSTALLATION, "team": TEAM, "target": "edge", "id": "web"},
        agent="lead",
        authority=authority,
        correlation={"form_id": "form_exp_1", "task_id": "task_exp_1", "agent_id": "lead", "reply_edge": "web"},
    )
    setup_entry = outbox.enqueue(
        kind="tool.setup.request",
        team=TEAM,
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
        audience={"installation": INSTALLATION, "team": TEAM, "target": "edge", "id": "web"},
        agent="lead",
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
    """C09: _fail_expired_tool_setup_run_piece runs apply/get_task_info/continue on owner_agent._runtime_loop."""

    import threading

    caplog.set_level(logging.WARNING)
    clock = _FakeClock()
    env = _build_agent_bridge(tmp_path, clock)
    outbox = env["outbox"]
    authority = root_task_token(
        env["gw_id"],
        team=TEAM,
        person_ref=PERSON_REF_ALICE,
        root_task_id="task_loop_1",
        request_id="req_loop_1",
        issued=clock.now,
    )

    agent_loop = asyncio.new_event_loop()
    loop_ready = threading.Event()

    def _run_agent_loop() -> None:
        asyncio.set_event_loop(agent_loop)
        loop_ready.set()
        agent_loop.run_forever()

    worker_thread = threading.Thread(target=_run_agent_loop, daemon=True)
    worker_thread.start()
    assert loop_ready.wait(timeout=5.0)
    caller_loop = asyncio.get_running_loop()
    assert agent_loop is not caller_loop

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

    fake_agent = SimpleNamespace(id="lead", _runtime_loop=agent_loop, task_manager=_FakeTaskManager())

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

    setup_entry = outbox.enqueue(
        kind="tool.setup.request",
        team=TEAM,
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
        audience={"installation": INSTALLATION, "team": TEAM, "target": "edge", "id": "web"},
        agent="lead",
        authority=authority,
        correlation={"setup_request_id": "setup_loop_1", "task_id": "task_loop_1", "agent_id": "lead", "reply_edge": "web"},
    )
    try:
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
    finally:
        agent_loop.call_soon_threadsafe(agent_loop.stop)
        worker_thread.join(timeout=5.0)
        agent_loop.close()

    # Stopped/closed agent loop skips cleanly with a warning rather than running on the wrong loop.
    observed_loops.clear()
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
    from custom_messages.contracts.routing_v1 import GatewayContext, MessageHeader, MessageMeta
    from custom_messages.contracts.task_v1 import Task
    from custom_messages.enums import MessageMetaType, ProgressState, RequesterType
    from tests.broker_access_support import signed_task_token, use_broker_authority_verifier
    from tests.protocol1_work_support import attach_agent_protocol1_work

    use_broker_authority_verifier()
    manager = TaskManager(db_path=str(tmp_path / "c06_manager.db"))
    manager.set_owner_identity("lead_c06", "TeamArchitect", TEAM, "TeamArchitect")
    resume_mock = AsyncMock()
    monkeypatch.setattr(task_message_runtime, "resume_task_with_directive", resume_mock)

    agent = SimpleNamespace(
        id="lead_c06",
        name="TeamArchitect",
        named_agent_type="TeamArchitect",
        team_id=TEAM,
        is_team_lead=True,
        task_manager=manager,
        _conversation_store=None,
        _conversation_compactor=None,
        _conversation_artifact_offloader=None,
        _conversation_summary_generator=None,
        _agent_id_by_name={},
        named_agent_type_queue_map={},
        _logger=logging.getLogger("test.c06"),
        team_comms=SimpleNamespace(send_message=AsyncMock()),
        _extract_team_id_from_routing_value=lambda _r: TEAM,
        _notify_context_after_turn=AsyncMock(),
        _complete_task_and_schedule_aar_review=AsyncMock(
            side_effect=lambda tid, ts: manager.complete_task(tid, ts)
        ),
    )
    p1 = attach_agent_protocol1_work(agent, tmp_path=tmp_path)

    p1_wire_header = MessageHeader(from_agent_id="gw_main", to_routing_path="lead_c06")
    p1_wire_meta = MessageMeta(
        from_agent_name="gw_main",
        requester_type=RequesterType.USER_REQUESTER,
        is_response_requested=False,
        gateway_context=GatewayContext(delivery_mode="interactive"),
    )

    def _add_p1_task(task_id: str) -> None:
        token = signed_task_token("user-1", team_id=TEAM)
        meta = MessageMeta(
            from_agent_name="user",
            msg_correlation_id=f"corr_{task_id}",
            conversation_id="conv_c06",
            requester_type=RequesterType.USER_REQUESTER,
            gateway_context=GatewayContext(
                delivery_ref=DELIVERY_REF,
                delivery_mode="interactive",
                canonical_user_id="user-1",
                task_context=token,
            ),
        )
        manager.add_task(
            Task(task_id=task_id, task_type=MessageMetaType.REQUEST, problem_statement="Store secret"),
            MessageHeader(from_agent_id="gw_main", response_routing_key="edge:web"),
            meta,
            owner_person_id="user-1",
        )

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
        await task_message_runtime._handle_secure_credential_collection_result(
            agent, res_active, p1_wire_header, p1_wire_meta
        )
        await task_message_runtime._handle_secure_credential_collection_result(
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
        await task_message_runtime._handle_secure_credential_collection_result(
            agent, res_complete, p1_wire_header, p1_wire_meta
        )
        assert manager.get_task_info("task_c06_completed") is None
        results_before_dup = len(p1.js.task_results())
        assert results_before_dup == 1
        await task_message_runtime._handle_secure_credential_collection_result(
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
        await task_message_runtime._handle_secure_credential_collection_result(
            agent, res_late, p1_wire_header, p1_wire_meta
        )
        # Second delivery of that same late result is ignored as duplicate.
        await task_message_runtime._handle_secure_credential_collection_result(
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
        await task_message_runtime._handle_secure_credential_collection_result(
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
    from custom_messages.contracts.routing_v1 import GatewayContext, MessageHeader, MessageMeta
    from custom_messages.contracts.task_v1 import Task
    from custom_messages.enums import MessageMetaType, ProgressState, RequesterType
    from tests.broker_access_support import signed_task_token, use_broker_authority_verifier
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
        _agent_id_by_name={},
        named_agent_type_queue_map={},
        _logger=logging.getLogger("test.setup_orphan"),
        team_comms=SimpleNamespace(send_message=AsyncMock()),
        _extract_team_id_from_routing_value=lambda _r: TEAM,
    )
    p1 = attach_agent_protocol1_work(agent, tmp_path=tmp_path)

    p1_wire_header = MessageHeader(from_agent_id="gw_main", to_routing_path="lead_setup")
    p1_wire_meta = MessageMeta(
        from_agent_name="gw_main",
        requester_type=RequesterType.USER_REQUESTER,
        is_response_requested=False,
        gateway_context=GatewayContext(delivery_mode="interactive"),
    )

    # Terminal in-memory task closes cleanly via stored edge:web + delivery_ref.
    manager.add_task(
        Task(task_id="task_setup_term", task_type=MessageMetaType.REQUEST, problem_statement="Link account"),
        MessageHeader(from_agent_id="gw_main", response_routing_key="edge:web"),
        MessageMeta(
            from_agent_name="user",
            msg_correlation_id="corr_term",
            conversation_id="conv_term",
            requester_type=RequesterType.USER_REQUESTER,
            gateway_context=GatewayContext(
                delivery_ref=DELIVERY_REF,
                delivery_mode="interactive",
                canonical_user_id="user-1",
                task_context=signed_task_token("user-1", team_id=TEAM),
            ),
        ),
        owner_person_id="user-1",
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
