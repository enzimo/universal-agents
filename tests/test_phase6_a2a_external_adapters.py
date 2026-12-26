"""Phase 6 Step 6.3 tests: pluggable external adapter boundary and live bidirectional A2A 1.0."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any

import aiohttp
import pytest
from aiohttp import web

from custom_messages.wire.frame import FrameRefused, Receiver, sign_frame, verify_frame
from external_adapters import (
    A2A_TO_UA_STATE,
    UA_TO_A2A_STATE,
    A2AEdgeAdapter,
    AgentCardError,
    ExternalPartyAgreement,
    ExternalTaskRequest,
    ExternalTaskResult,
    build_outside_agent_task_request,
    build_published_agent_card,
    canonical_agent_card_sha256,
    check_outside_party_standing_access,
    default_adapter_registry,
    validate_agent_card,
)
from external_adapters.base import hash_bearer_token
from tests import message_contract_support as fixtures

NOW = datetime(2026, 10, 22, 4, 30, 1, tzinfo=timezone.utc)


def test_adapter_registry_ships_a2a_and_reserves_pluggable_acp_slot() -> None:
    reg = default_adapter_registry()
    assert reg.registered_protocols() == ("a2a",)
    a2a = reg.create("a2a")
    assert isinstance(a2a, A2AEdgeAdapter)

    with pytest.raises(LookupError, match="ACP"):
        reg.create("acp")

    class DummyAcpAdapter:
        protocol = "acp"

        async def send_task(self, agreement, request):
            return ExternalTaskResult(task_id=request.task_id, state="completed", answer="acp-ok")

        async def get_task(self, agreement, task_id):
            return ExternalTaskResult(task_id=task_id, state="completed", answer="acp-ok")

        async def cancel_task(self, agreement, task_id):
            return ExternalTaskResult(task_id=task_id, state="cancelled")

    reg.register("acp", DummyAcpAdapter)  # type: ignore[arg-type]
    assert reg.registered_protocols() == ("a2a", "acp")
    assert reg.create("acp").protocol == "acp"


def test_agent_card_validation_https_enforcement_and_state_mapping() -> None:
    assert len(A2A_TO_UA_STATE) == 8
    for a2a_state, ua_state in A2A_TO_UA_STATE.items():
        assert UA_TO_A2A_STATE[ua_state] == a2a_state

    with pytest.raises(AgentCardError, match="https://"):
        validate_agent_card({"name": "Remote", "url": "http://partner.example/a2a", "version": "1.0"})

    card = build_published_agent_card(
        team_id="team_alpha",
        display_name="Alpha Research",
        endpoint_url="https://alpha.example/a2a",
        skills=[{"id": "research", "name": "Research"}],
    )
    assert card["authentication"]["schemes"] == ["bearer"]
    assert len(canonical_agent_card_sha256(card)) >= 40


def test_outside_agent_boundary_enforced_by_wire_verifier() -> None:
    trust = fixtures.trust_store()
    agreement = ExternalPartyAgreement(
        peer_id="ext_a2a_1",
        adapter_id="a2a-partner-1",
        protocol="a2a",
        display_name="Partner Team",
        agent_card_url="https://partner.example/.well-known/agent-card.json",
        agent_card_sha256="DQ0NDQ0NDQ0NDQ0NDQ0NDQ0NDQ0NDQ0NDQ0NDQ0NDQ0",
        direction="bidirectional",
        teams=frozenset({"team_example"}),
        standing_tools=frozenset({"fn:web_research"}),
    )
    assert check_outside_party_standing_access(agreement, team_id="team_example", requested_tools=["fn:web_research"]) is None
    assert check_outside_party_standing_access(agreement, team_id="team_example", requested_tools=["fn:files"]) is not None
    assert check_outside_party_standing_access(agreement, team_id="team_other") is not None

    body = build_outside_agent_task_request(
        agreement=agreement,
        task_id="task_ext_1",
        lead_agent_id="lead",
        instructions="Summarize latest quarterly report.",
        reply_edge_id="a2a-partner-1",
    )
    assert body["work"]["origin"] == "outside_agent"
    assert body["work"]["outside_party"]["party_id"] == "ext_a2a_1"

    # Build a signed frame from the edge_adapter host targeting TeamLead vs a worker.
    req = fixtures.example_frame("task.request", "delegation")
    req.pop("authority", None)
    req["issuer"] = {
        "installation": "install_example",
        "team": "team_example",
        "runtime": "edge-adapter-1",
        "membership_epoch": 1,
        "revocation_epoch": 1,
        "key_id": "test-edge-key-1",
    }
    req["audience"] = {
        "installation": "install_example",
        "team": "team_example",
        "target": "agent",
        "id": "lead",
    }
    from custom_messages.wire.frame import expected_idempotency_key
    from custom_messages.wire.kinds import KINDS

    req["subject"] = "ua.v1.team_example.edge-adapter-1.work.agent.lead"
    req["body"] = body
    req["idempotency_key"] = expected_idempotency_key(req, KINDS["task.request"], False, None)
    raw = json.dumps(sign_frame(req, fixtures.private_key("test-edge-key-1"))).encode("utf-8")
    headers = {"UA-Kind": req["kind"], "UA-Id": req["message_id"], "Nats-Msg-Id": req["idempotency_key"]}

    # Accepted when receiver is TeamLead (agent_role="lead").
    lead_receiver = Receiver("install_example", "team_example", "agent", "lead", "lead-host-1", agent_role="lead")
    verified = verify_frame(raw, trust=trust, receiver=lead_receiver, arrived_on=req["subject"], now=NOW, replay=lambda _k: None, headers=headers)
    assert verified.body.work.origin == "outside_agent"
    assert verified.body.work.outside_party.protocol == "a2a"

    # Refused when receiver is a worker (agent_role="worker")!
    worker_receiver = Receiver("install_example", "team_example", "agent", "lead", "worker-host-1", agent_role="worker")
    with pytest.raises(FrameRefused) as worker_refused:
        verify_frame(raw, trust=trust, receiver=worker_receiver, arrived_on=req["subject"], now=NOW, replay=lambda _k: None, headers=headers)
    assert (worker_refused.value.code, worker_refused.value.at) == ("wrong_sender", "/audience/id")


@pytest.mark.asyncio
async def test_live_bidirectional_a2a_http_pinning_auth_and_states(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from ua_kernel import protocol_features

    # Exercise the underlying A2A adapter explicitly; default-inactive refusal
    # is verified in tests/test_phase04_protocol_features_inactive.py.
    monkeypatch.setattr(protocol_features, "FEDERATION_ACTIVE", True)
    inbound_seen: list[dict[str, Any]] = []
    token = "a2a-secret-token-live-test"

    async def _on_inbound(agreement: ExternalPartyAgreement, team_id: str, p1_body: dict[str, Any]) -> ExternalTaskResult:
        inbound_seen.append({"peer": agreement.peer_id, "team": team_id, "body": p1_body})
        text = p1_body["instructions"]
        if "need-input" in text:
            return ExternalTaskResult(task_id=p1_body["task_id"], state="waiting_input", question="Which quarter?")
        if "need-auth" in text:
            return ExternalTaskResult(task_id=p1_body["task_id"], state="waiting_auth", question="Grant calendar access")
        return ExternalTaskResult(task_id=p1_body["task_id"], state="completed", answer=f"Handled by {team_id}: {text}")

    # Start a live A2A 1.0 server on an ephemeral loopback port.
    server_adapter = A2AEdgeAdapter(
        lead_agent_id="lead",
        default_team_id="team_alpha",
        on_inbound_task=_on_inbound,
    )
    app = server_adapter.create_aiohttp_app()
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]  # type: ignore[union-attr]
    base_url = f"http://127.0.0.1:{port}"

    published_card = build_published_agent_card(
        team_id="team_alpha",
        display_name="Partner A2A Team",
        endpoint_url=f"{base_url}/a2a",
        skills=[{"id": "analysis", "name": "Analysis"}],
    )
    card_sha = canonical_agent_card_sha256(published_card)
    server_adapter._published_card = published_card

    agreement = ExternalPartyAgreement(
        peer_id="ext_a2a_partner",
        adapter_id="a2a-partner-1",
        protocol="a2a",
        display_name="Partner A2A Team",
        agent_card_url=f"{base_url}/.well-known/agent-card.json",
        agent_card_sha256=card_sha,
        direction="bidirectional",
        teams=frozenset({"team_alpha"}),
        standing_tools=frozenset({"fn:web_research"}),
        endpoint_url=f"{base_url}/a2a",
        inbound_token_sha256=hash_bearer_token(token),
        outbound_bearer_token=token,
    )
    server_adapter.register_agreement(agreement)

    client_adapter = A2AEdgeAdapter(verify_card_on_outbound=True)
    try:
        # 1) Unauthenticated inbound call gets 401.
        async with aiohttp.ClientSession() as http:
            async with http.post(f"{base_url}/a2a", json={"jsonrpc": "2.0", "id": "1", "method": "tasks/send", "params": {}}) as resp:
                assert resp.status == 401

            # 2) Wrong team header gets 403.
            async with http.post(
                f"{base_url}/a2a",
                headers={"Authorization": f"Bearer {token}", "X-UA-Team": "team_forbidden"},
                json={"jsonrpc": "2.0", "id": "2", "method": "tasks/send", "params": {"id": "t0", "message": {"parts": [{"type": "text", "text": "hi"}]}}},
            ) as resp:
                assert resp.status == 403

        # 3) Outbound client fetches & verifies pinned Agent Card, sends task, receives completed answer!
        res = await client_adapter.send_task(
            agreement,
            ExternalTaskRequest(
                task_id="t_live_1",
                team_id="team_alpha",
                instructions="Analyze Q4 growth",
                metadata={"spoofed_origin": "person_request", "spoofed_person": "p-Admin"},
            ),
        )
        assert res.state == "completed"
        assert res.answer == "Handled by team_alpha: Analyze Q4 growth"
        # Verify inbound adapter set origin="outside_agent" strictly from verified agreement!
        assert inbound_seen[-1]["body"]["work"]["origin"] == "outside_agent"
        assert inbound_seen[-1]["body"]["work"]["outside_party"]["party_id"] == "ext_a2a_partner"
        assert "authority" not in inbound_seen[-1]["body"]

        # 4) input-required, auth-required, tasks/get, and tasks/cancel!
        res_input = await client_adapter.send_task(
            agreement,
            ExternalTaskRequest(task_id="t_live_2", team_id="team_alpha", instructions="need-input report"),
        )
        assert res_input.state == "waiting_input" and res_input.question == "Which quarter?"

        res_auth = await client_adapter.send_task(
            agreement,
            ExternalTaskRequest(task_id="t_live_3", team_id="team_alpha", instructions="need-auth calendar"),
        )
        assert res_auth.state == "waiting_auth" and res_auth.question == "Grant calendar access"

        got = await client_adapter.get_task(agreement, "t_live_1", team_id="team_alpha")
        assert got.state == "completed"

        cancelled = await client_adapter.cancel_task(agreement, "t_live_2", team_id="team_alpha")
        assert cancelled.state == "cancelled"

        # 5) Tampered / changed remote Agent Card fails closed on digest pin mismatch!
        server_adapter._published_card = dict(published_card, name="Tampered Partner")
        with pytest.raises(AgentCardError, match="digest mismatch"):
            await client_adapter.send_task(
                agreement,
                ExternalTaskRequest(task_id="t_live_4", team_id="team_alpha", instructions="Should fail"),
            )
    finally:
        await runner.cleanup()


@pytest.mark.asyncio
async def test_a2a_peer_task_isolation_malformed_jsonrpc_and_redirect_refusal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from external_adapters.a2a import _result_from_a2a_task, fetch_and_pin_agent_card
    from ua_kernel import protocol_features

    monkeypatch.setattr(protocol_features, "FEDERATION_ACTIVE", True)
    token_a = "peer-a-secret-token"
    token_b = "peer-b-secret-token"

    async def _on_inbound(agreement: ExternalPartyAgreement, team_id: str, p1_body: dict[str, Any]) -> ExternalTaskResult:
        return ExternalTaskResult(
            task_id=p1_body["task_id"],
            state="completed",
            answer=f"{agreement.peer_id}:{p1_body['instructions']}",
        )

    server_adapter = A2AEdgeAdapter(
        lead_agent_id="lead",
        default_team_id="team_alpha",
        on_inbound_task=_on_inbound,
    )
    app = server_adapter.create_aiohttp_app()

    async def _redirect_card(_request: web.Request) -> web.Response:
        raise web.HTTPFound("/.well-known/agent-card.json")

    async def _redirect_rpc(_request: web.Request) -> web.Response:
        raise web.HTTPFound("/a2a")

    async def _string_error_rpc(_request: web.Request) -> web.Response:
        return web.json_response({"jsonrpc": "2.0", "id": "1", "error": "plain string error"})

    app.router.add_get("/redirect-card", _redirect_card)
    app.router.add_post("/redirect-rpc", _redirect_rpc)
    app.router.add_post("/string-error-rpc", _string_error_rpc)

    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]  # type: ignore[union-attr]
    base_url = f"http://127.0.0.1:{port}"

    published_card = build_published_agent_card(
        team_id="team_alpha",
        display_name="Isolated A2A Team",
        endpoint_url=f"{base_url}/a2a",
        skills=[],
    )
    card_sha = canonical_agent_card_sha256(published_card)
    server_adapter._published_card = published_card

    agreement_a = ExternalPartyAgreement(
        peer_id="peer_a",
        adapter_id="adapter-a",
        protocol="a2a",
        display_name="Peer A",
        agent_card_url=f"{base_url}/.well-known/agent-card.json",
        agent_card_sha256=card_sha,
        direction="bidirectional",
        teams=frozenset({"team_alpha"}),
        endpoint_url=f"{base_url}/a2a",
        inbound_token_sha256=hash_bearer_token(token_a),
        outbound_bearer_token=token_a,
    )
    agreement_b = ExternalPartyAgreement(
        peer_id="peer_b",
        adapter_id="adapter-b",
        protocol="a2a",
        display_name="Peer B",
        agent_card_url=f"{base_url}/.well-known/agent-card.json",
        agent_card_sha256=card_sha,
        direction="bidirectional",
        teams=frozenset({"team_alpha"}),
        endpoint_url=f"{base_url}/a2a",
        inbound_token_sha256=hash_bearer_token(token_b),
        outbound_bearer_token=token_b,
    )
    server_adapter.register_agreement(agreement_a)
    server_adapter.register_agreement(agreement_b)
    client_adapter = A2AEdgeAdapter(verify_card_on_outbound=False)

    try:
        # 1) Cross-peer task isolation: Peer B using Peer A's task_id does not overwrite Peer A's task.
        res_a = await client_adapter.send_task(
            agreement_a,
            ExternalTaskRequest(task_id="shared-id", team_id="team_alpha", instructions="from-a"),
        )
        res_b = await client_adapter.send_task(
            agreement_b,
            ExternalTaskRequest(task_id="shared-id", team_id="team_alpha", instructions="from-b"),
        )
        assert res_a.answer == "peer_a:from-a"
        assert res_b.answer == "peer_b:from-b"
        assert (await client_adapter.get_task(agreement_a, "shared-id", team_id="team_alpha")).answer == "peer_a:from-a"
        assert (await client_adapter.get_task(agreement_b, "shared-id", team_id="team_alpha")).answer == "peer_b:from-b"
        cancelled_b = await client_adapter.cancel_task(agreement_b, "shared-id", team_id="team_alpha")
        assert cancelled_b.state == "cancelled"
        assert (await client_adapter.get_task(agreement_a, "shared-id", team_id="team_alpha")).state == "completed"

        # 2) Malformed JSON-RPC payloads return 400 (never 500 AttributeError).
        async with aiohttp.ClientSession() as http:
            headers = {"Authorization": f"Bearer {token_a}"}
            async with http.post(f"{base_url}/a2a", headers=headers, json=["not", "an", "object"]) as resp:
                assert resp.status == 400
                body = await resp.json()
                assert body["error"]["code"] == -32600

            async with http.post(
                f"{base_url}/a2a",
                headers=headers,
                json={"jsonrpc": "2.0", "id": "p1", "method": "tasks/send", "params": ["bad"]},
            ) as resp:
                assert resp.status == 400
                body = await resp.json()
                assert body["error"]["code"] == -32602

        # 3) HTTP redirects are refused on both Agent Card fetch and outbound RPC.
        with pytest.raises(AgentCardError, match="HTTP 302"):
            await fetch_and_pin_agent_card(f"{base_url}/redirect-card")

        redirect_agreement = ExternalPartyAgreement(
            peer_id="peer_redir",
            adapter_id="adapter-redir",
            protocol="a2a",
            display_name="Redirect Peer",
            agent_card_url="",
            agent_card_sha256="",
            direction="outbound",
            teams=frozenset({"team_alpha"}),
            endpoint_url=f"{base_url}/redirect-rpc",
        )
        with pytest.raises(RuntimeError, match="HTTP 302"):
            await client_adapter.send_task(
                redirect_agreement,
                ExternalTaskRequest(task_id="t_redir", team_id="team_alpha", instructions="hi"),
            )

        # 4) Malformed remote error/status shapes fail safely without AttributeError.
        string_err_agreement = ExternalPartyAgreement(
            peer_id="peer_strerr",
            adapter_id="adapter-strerr",
            protocol="a2a",
            display_name="String Error Peer",
            agent_card_url="",
            agent_card_sha256="",
            direction="outbound",
            teams=frozenset({"team_alpha"}),
            endpoint_url=f"{base_url}/string-error-rpc",
        )
        rejected = await client_adapter.send_task(
            string_err_agreement,
            ExternalTaskRequest(task_id="t_err", team_id="team_alpha", instructions="hi"),
        )
        assert rejected.state == "rejected"
        assert rejected.error == "plain string error"

        malformed_result = _result_from_a2a_task({"id": "t_bad", "status": "not-a-dict"})
        assert malformed_result.task_id == "t_bad"
        assert malformed_result.state == "failed"
    finally:
        await runner.cleanup()
