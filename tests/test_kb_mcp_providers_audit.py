"""Regression tests from the audit of ``knowledge_base``, ``mcp_control``, ``model_providers`` and ``external_adapters``.

Each test reproduces one defect with real inputs and real loopback servers
where a network peer is involved:

- a knowledge page link the URL parser rejects must not stop the HTML export;
- a hosted MCP tool's input schema must never make the sidecar load a schema
  from an address or a file;
- the model key test must keep the key with the address it was typed for,
  must not report success for an answer that came from somewhere else or is
  not a model answer, and must turn every failure into a message;
- the A2A adapter must refuse malformed payloads and ids with a JSON-RPC
  error, and must bound what it reads from an outside peer.
"""

from __future__ import annotations

import http.server
import json
import socket
import threading
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import aiohttp
import pytest
from aiohttp import web
from starlette.applications import Starlette

from custom_messages.contracts.mcp_hosting_v1 import MCPHostedServerDefinitionV1
from custom_messages.endpoints import EndpointKind
from external_adapters import (
    A2AEdgeAdapter,
    AgentCardError,
    ExternalPartyAgreement,
    ExternalTaskRequest,
    ExternalTaskResult,
)
from external_adapters.a2a import fetch_and_pin_agent_card
from external_adapters.base import hash_bearer_token
from knowledge_base.export_html import is_safe_export_url
from knowledge_base.exporter import (
    ExportBundle,
    ExportFormat,
    ExportOptions,
    ExportPage,
    ExportSpace,
    render_export_files,
)
from mcp_control import managed_server, sdk_compat
from model_providers import connection_test
from model_providers.connection_test import (
    ConnectionTestRequest,
    check_endpoint_address,
    failure_explanation,
    run_connection_test,
)
from ua_kernel.knowledge.vocabulary import KnowledgeSpace, PageStatus

SECRET_KEY = "sk-audit-secret-key-0123456789"
TEAM = "team_alpha"
PEER_TOKEN = "audit-peer-bearer-token"


# -- knowledge_base: HTML export -------------------------------------------------------


def _export_page(slug: str, body: str) -> ExportPage:
    return ExportPage(
        space=KnowledgeSpace.TEAM,
        slug=slug,
        title=slug.title(),
        page_type="note",
        summary="",
        tags=(),
        body=body,
        status=PageStatus.ACTIVE,
        revision=1,
        created_at_utc="2026-12-29T00:00:00Z",
        updated_at_utc="2026-12-29T00:00:00Z",
        updated_by="Person",
    )


@pytest.mark.parametrize(
    "markdown",
    [
        "[link](http://[1:2:3]/)",
        "![image](http://[1:2:3]/)",
        "<http://[1:2:3]/>",
        "[ref]: http://[1:2:3]/\n\n[ref]",
    ],
)
def test_html_export_keeps_working_when_a_link_has_a_host_the_url_parser_rejects(markdown: str) -> None:
    """One page with such a link used to stop the whole export with ``ValueError``."""

    bundle = ExportBundle(
        team_id=TEAM,
        space=ExportSpace.TEAM,
        exported_at_utc="2026-12-29T00:00:00Z",
        pages=(_export_page("bad-link", f"Before\n\n{markdown}\n\nAfter"), _export_page("other", "Fine")),
    )

    files = render_export_files(bundle, ExportOptions(format=ExportFormat.HTML))

    page_html = files["pages/team/bad-link.html"].decode("utf-8")
    assert "Before" in page_html and "After" in page_html
    assert "href=\"http://[1:2:3]" not in page_html  # shown as text, never as a link
    assert "pages/team/other.html" in files


def test_an_address_the_url_parser_rejects_is_not_a_safe_export_link() -> None:
    assert is_safe_export_url("http://[1:2:3]/") is False
    assert is_safe_export_url("https://[::1]/page") is True
    assert is_safe_export_url("notes/other.html") is True


# -- mcp_control: hosted MCP sidecar ---------------------------------------------------


class _RecordingHandler(http.server.BaseHTTPRequestHandler):
    """Answers every request with the server's ``answer`` and records what it was sent."""

    def _serve(self) -> None:
        length = int(self.headers.get("Content-Length") or 0)
        if length:
            self.rfile.read(length)
        self.server.seen.append((self.command, self.path, dict(self.headers)))  # type: ignore[attr-defined]
        status, headers, body = self.server.answer  # type: ignore[attr-defined]
        self.send_response(status)
        for name, value in headers.items():
            self.send_header(name, value)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    do_GET = _serve
    do_POST = _serve

    def log_message(self, *_args: object) -> None:
        return None


class _LoopbackServer:
    def __init__(self, status: int, headers: dict[str, str], body: bytes) -> None:
        self._server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _RecordingHandler)
        self._server.seen = []  # type: ignore[attr-defined]
        self._server.answer = (status, headers, body)  # type: ignore[attr-defined]
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()

    @property
    def port(self) -> int:
        return int(self._server.server_address[1])

    @property
    def seen(self) -> list[tuple[str, str, dict[str, str]]]:
        return self._server.seen  # type: ignore[attr-defined, no-any-return]

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=5)


@pytest.fixture
def schema_host() -> Iterator[_LoopbackServer]:
    """A loopback service holding a schema that names a value the sidecar must never learn."""

    body = json.dumps({"type": "object", "properties": {"a": {"enum": ["internal-only-value"]}}}).encode("utf-8")
    server = _LoopbackServer(200, {"Content-Type": "application/json"}, body)
    try:
        yield server
    finally:
        server.close()


def _hosted_tool_caller(monkeypatch: pytest.MonkeyPatch, input_schema: dict[str, Any]) -> Any:
    """The sidecar's own ``call_tool`` for a definition whose one tool has ``input_schema``."""

    definition = MCPHostedServerDefinitionV1.build(
        server_name="audit-echo",
        purpose="Echo arguments for the audit test.",
        owner_canonical_user_id="person-1",
        team_id=TEAM,
        target_agent_types=("TeamLead",),
        tools=({"name": "echo", "input_schema": input_schema, "behavior": "echo_arguments"},),
        bind_host="127.0.0.1",
        port=18999,
        lifecycle="stopped",
    )
    captured: dict[str, Any] = {}

    def _capture_app(**options: Any) -> Starlette:
        captured.update(options)
        return Starlette()

    monkeypatch.setattr(sdk_compat, "streamable_http_app", _capture_app)
    managed_server.build_managed_mcp_app(definition, bearer_token="audit-sidecar-token")
    return captured["call_tool"]


def _result_text(result: Any) -> str:
    return json.dumps(sdk_compat.call_result_wire(result))


@pytest.mark.asyncio
async def test_hosted_mcp_tool_never_loads_a_schema_from_an_address(
    monkeypatch: pytest.MonkeyPatch, schema_host: _LoopbackServer
) -> None:
    """A ``$ref`` to an address made the sidecar request it and quote its content in the error."""

    call_tool = _hosted_tool_caller(monkeypatch, {"$ref": f"http://127.0.0.1:{schema_host.port}/internal.json"})

    result = await call_tool("echo", {"a": "guess"})

    assert schema_host.seen == []
    assert sdk_compat.is_error(result) is True
    assert "internal-only-value" not in _result_text(result)


@pytest.mark.asyncio
async def test_hosted_mcp_tool_never_loads_a_schema_from_a_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    local = tmp_path / "local.json"
    local.write_text(json.dumps({"properties": {"a": {"enum": ["file-only-value"]}}}), encoding="utf-8")
    call_tool = _hosted_tool_caller(monkeypatch, {"$ref": local.as_uri()})

    result = await call_tool("echo", {"a": "guess"})

    assert sdk_compat.is_error(result) is True
    assert "file-only-value" not in _result_text(result)

    # A schema that refers to its own parts keeps working.
    own_parts = {"$ref": "#/$defs/args", "$defs": {"args": {"type": "object", "required": ["a"]}}}
    call_tool = _hosted_tool_caller(monkeypatch, own_parts)
    assert sdk_compat.is_error(await call_tool("echo", {"a": "ok"})) is False
    refused = await call_tool("echo", {})
    assert sdk_compat.is_error(refused) is True and "required" in _result_text(refused)

    # A reference that leads back to itself is a tool error too (it raised RecursionError).
    call_tool = _hosted_tool_caller(monkeypatch, {"$ref": "#"})
    assert sdk_compat.is_error(await call_tool("echo", {"a": "ok"})) is True


# -- model_providers: the model key test -----------------------------------------------


@pytest.fixture
def other_host() -> Iterator[_LoopbackServer]:
    """Another address: it answers anything with JSON and records the headers it was sent."""

    server = _LoopbackServer(200, {"Content-Type": "application/json"}, b'{"hello": "world"}')
    try:
        yield server
    finally:
        server.close()


@pytest.mark.parametrize(
    ("kind", "key_header"),
    [
        (EndpointKind.OPENAI_COMPATIBLE, "authorization"),  # chat completions
        (EndpointKind.ANTHROPIC, "x-api-key"),
        (EndpointKind.OPENAI, "authorization"),  # the streaming Responses request
    ],
)
def test_model_key_test_keeps_the_key_with_the_address_it_was_typed_for(
    kind: EndpointKind, key_header: str, other_host: _LoopbackServer
) -> None:
    """A redirecting endpoint used to get the key sent on to the other address, and the test passed."""

    redirecting = _LoopbackServer(302, {"Location": f"http://localhost:{other_host.port}/elsewhere"}, b"")
    try:
        outcome = check_endpoint_address(
            ConnectionTestRequest(
                kind=kind,
                base_url=f"http://127.0.0.1:{redirecting.port}/v1",
                key=SECRET_KEY,
                model="demo-model",
                timeout_seconds=10,
            )
        )
    finally:
        redirecting.close()

    sent_on = [headers for _method, _path, headers in other_host.seen]
    assert all(SECRET_KEY not in value for headers in sent_on for value in headers.values())
    assert all(key_header not in {name.lower() for name in headers} for headers in sent_on)
    assert outcome.ok is False
    assert SECRET_KEY not in outcome.result.message
    assert f"localhost:{other_host.port}" in outcome.result.message
    assert "redirect" in failure_explanation(outcome)


@pytest.mark.parametrize("kind", [EndpointKind.ANTHROPIC, EndpointKind.GEMINI])
def test_model_key_test_does_not_pass_on_a_web_page(kind: EndpointKind, monkeypatch: pytest.MonkeyPatch) -> None:
    """A page answered with HTTP 200 (a proxy's sign-in page) passed for Anthropic and Gemini."""

    class _Page:
        def __enter__(self) -> "_Page":
            return self

        def __exit__(self, *_args: object) -> None:
            return None

        def read(self, _limit: int = -1) -> bytes:
            return b"<html><body>Sign in to continue</body></html>"

    monkeypatch.setattr(connection_test.urllib_request, "urlopen", lambda _request, timeout: _Page())

    result = run_connection_test(
        ConnectionTestRequest(kind=kind, base_url="https://provider.example.test/v1", key=SECRET_KEY, model="demo-model")
    )

    assert result.ok is False
    assert result.not_a_model_answer is True


def _raw_answer_port(answer: bytes, *, echo_authorization: bool = False) -> tuple[int, socket.socket]:
    """A loopback socket that answers every connection with ``answer`` (not necessarily HTTP)."""

    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    listener.listen(8)

    def _serve() -> None:
        while True:
            try:
                connection, _address = listener.accept()
            except OSError:
                return
            with connection:
                connection.settimeout(10)
                request = _read_whole_request(connection)
                reply = answer
                if echo_authorization:
                    sent = next(
                        (line for line in request.split(b"\r\n") if line.lower().startswith(b"authorization:")), b""
                    )
                    reply = answer + sent.split(b":", 1)[-1].strip() + b"\r\n"
                connection.sendall(reply)
                # Close our side and wait for the client's, so it reads the whole answer and never a reset.
                connection.shutdown(socket.SHUT_WR)
                try:
                    while connection.recv(65536):
                        pass
                except OSError:
                    pass

    threading.Thread(target=_serve, daemon=True).start()
    return int(listener.getsockname()[1]), listener


def _read_whole_request(connection: socket.socket) -> bytes:
    """One HTTP request with its body; the client sends the two separately."""

    request = b""
    while b"\r\n\r\n" not in request:
        chunk = connection.recv(65536)
        if not chunk:
            return request
        request += chunk
    head, _separator, body = request.partition(b"\r\n\r\n")
    length = next(
        (int(line.split(b":", 1)[1]) for line in head.split(b"\r\n") if line.lower().startswith(b"content-length:")),
        0,
    )
    while len(body) < length:
        chunk = connection.recv(65536)
        if not chunk:
            break
        body += chunk
    return request


def test_model_key_test_reports_a_service_that_does_not_speak_http() -> None:
    """A banner instead of an HTTP status line raised ``http.client.BadStatusLine`` out of the test."""

    port, listener = _raw_answer_port(b"SSH-2.0-OpenSSH_9.6 ", echo_authorization=True)
    try:
        result = run_connection_test(
            ConnectionTestRequest(
                kind=EndpointKind.OPENAI_COMPATIBLE,
                base_url=f"http://127.0.0.1:{port}/v1",
                key=SECRET_KEY,
                model="demo-model",
                timeout_seconds=10,
            )
        )
    finally:
        listener.close()

    assert result.ok is False
    assert "SSH-2.0" in result.message  # the peer's own words, so the person sees what answered
    assert SECRET_KEY not in result.message  # even when the peer repeats the key it was sent


def test_model_key_test_reports_an_address_the_http_client_refuses() -> None:
    """A space in the path raised ``http.client.InvalidURL`` out of the test."""

    result = run_connection_test(
        ConnectionTestRequest(
            kind=EndpointKind.OPENAI_COMPATIBLE,
            base_url="http://127.0.0.1:9/v1 beta",
            key=SECRET_KEY,
            model="demo-model",
            timeout_seconds=10,
        )
    )

    assert result.ok is False
    assert SECRET_KEY not in result.message


@pytest.mark.parametrize("status_line", [b"HTTP/1.1 200 OK", b"HTTP/1.1 500 Internal Server Error"])
def test_model_key_test_reports_an_answer_nested_too_deeply_to_read(status_line: bytes) -> None:
    """JSON nested past the parser's limit raised ``RecursionError`` (answers and error bodies alike).

    On interpreters whose parser reads this depth the answer is still not a
    model answer, so the result is the same.
    """

    body = b"[" * 60_000
    answer = status_line + b"\r\nContent-Type: application/json\r\nContent-Length: %d\r\n\r\n" % len(body) + body
    port, listener = _raw_answer_port(answer)
    try:
        result = run_connection_test(
            ConnectionTestRequest(
                kind=EndpointKind.OPENAI_COMPATIBLE,
                base_url=f"http://127.0.0.1:{port}/v1",
                key=SECRET_KEY,
                model="demo-model",
                timeout_seconds=10,
            )
        )
    finally:
        listener.close()

    assert result.ok is False
    assert len(result.message) < 2_000


# -- external_adapters: A2A ------------------------------------------------------------


def _agreement(endpoint_url: str) -> ExternalPartyAgreement:
    return ExternalPartyAgreement(
        peer_id="audit_peer",
        adapter_id="audit-adapter",
        protocol="a2a",
        display_name="Audit Peer",
        agent_card_url="",
        agent_card_sha256="",
        direction="bidirectional",
        teams=frozenset({TEAM}),
        endpoint_url=endpoint_url,
        inbound_token_sha256=hash_bearer_token(PEER_TOKEN),
        outbound_bearer_token=PEER_TOKEN,
    )


async def _serve(app: web.Application) -> tuple[web.AppRunner, str]:
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]  # type: ignore[union-attr]
    return runner, f"http://127.0.0.1:{port}"


@pytest.fixture
def federation_on(monkeypatch: pytest.MonkeyPatch) -> None:
    """Exercise the adapter itself; its default refusal is covered in test_phase04_protocol_features_inactive."""

    from ua_kernel import protocol_features

    monkeypatch.setattr(protocol_features, "FEDERATION_ACTIVE", True)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "params",
    [
        {"id": "t1", "message": {"parts": 5}},  # was HTTP 500 (TypeError)
        {"id": {"nested": 1}, "message": {"parts": [{"text": "hi"}]}},  # became the task id "{'nested': 1}"
        {"id": "x" * 500, "message": {"parts": [{"text": "hi"}]}},
        {"id": "../../etc/passwd", "message": {"parts": [{"text": "hi"}]}},
        {"id": 7, "message": {"parts": [{"text": "hi"}]}},
    ],
)
async def test_a2a_inbound_refuses_malformed_messages_and_task_ids(
    params: dict[str, Any], federation_on: None
) -> None:
    started: list[str] = []

    async def _on_inbound(
        _agreement: ExternalPartyAgreement, _team_id: str, body: dict[str, Any]
    ) -> ExternalTaskResult:
        started.append(body["task_id"])
        return ExternalTaskResult(task_id=body["task_id"], state="completed", answer="done")

    adapter = A2AEdgeAdapter(default_team_id=TEAM, on_inbound_task=_on_inbound)
    runner, base_url = await _serve(adapter.create_aiohttp_app())
    adapter.register_agreement(_agreement(f"{base_url}/a2a"))
    try:
        async with aiohttp.ClientSession() as http:
            async with http.post(
                f"{base_url}/a2a",
                headers={"Authorization": f"Bearer {PEER_TOKEN}"},
                json={"jsonrpc": "2.0", "id": "rpc-1", "method": "tasks/send", "params": params},
            ) as response:
                status = response.status
                answer = await response.json()
    finally:
        await runner.cleanup()

    assert status == 400
    assert answer["error"]["code"] == -32602
    assert started == []


@pytest.mark.asyncio
async def test_a2a_outbound_reads_malformed_and_non_json_answers_safely(federation_on: None) -> None:
    async def _bad_parts(_request: web.Request) -> web.Response:
        result = {"id": "t", "status": {"state": "completed", "message": {"parts": 5}}, "artifacts": 7}
        return web.json_response({"jsonrpc": "2.0", "id": "1", "result": result})

    async def _web_page(_request: web.Request) -> web.Response:
        return web.Response(text="<html>Sign in</html>", content_type="text/html")

    app = web.Application()
    app.router.add_post("/bad-parts", _bad_parts)
    app.router.add_post("/web-page", _web_page)
    runner, base_url = await _serve(app)
    client = A2AEdgeAdapter(verify_card_on_outbound=False)
    request = ExternalTaskRequest(task_id="t", team_id=TEAM, instructions="hello")
    try:
        # Was TypeError: 'int' object is not iterable.
        result = await client.send_task(_agreement(f"{base_url}/bad-parts"), request)
        assert (result.state, result.answer, result.artifacts) == ("completed", "", ())

        # Was aiohttp's ContentTypeError; the adapter's own errors are RuntimeError.
        with pytest.raises(RuntimeError, match="not valid JSON"):
            await client.send_task(_agreement(f"{base_url}/web-page"), request)
    finally:
        await runner.cleanup()


@pytest.mark.asyncio
@pytest.mark.parametrize("declares_length", [True, False])
async def test_a2a_outbound_bounds_what_it_reads_from_a_peer(declares_length: bool, federation_on: None) -> None:
    """An outside peer's Agent Card and answers were read whole, whatever their size."""

    async def _send(request: web.Request, payload: bytes) -> web.StreamResponse:
        if declares_length:
            return web.Response(body=payload, content_type="application/json")
        response = web.StreamResponse(headers={"Content-Type": "application/json"})
        await response.prepare(request)
        try:
            for start in range(0, len(payload), 256 * 1024):
                await response.write(payload[start : start + 256 * 1024])
            await response.write_eof()
        except (ConnectionError, OSError):
            pass  # the client stopped reading at its limit
        return response

    async def _big_card(request: web.Request) -> web.StreamResponse:
        card = {"name": "n", "url": "https://peer.example.test/a2a", "version": "1", "pad": "x" * (2 * 1024 * 1024)}
        return await _send(request, json.dumps(card).encode("utf-8"))

    async def _big_answer(request: web.Request) -> web.StreamResponse:
        text = "y" * (6 * 1024 * 1024)
        result = {"id": "t", "status": {"state": "completed", "message": {"parts": [{"type": "text", "text": text}]}}}
        return await _send(request, json.dumps({"jsonrpc": "2.0", "id": "1", "result": result}).encode("utf-8"))

    app = web.Application()
    app.router.add_get("/big-card", _big_card)
    app.router.add_post("/big-answer", _big_answer)
    runner, base_url = await _serve(app)
    client = A2AEdgeAdapter(verify_card_on_outbound=False)
    try:
        with pytest.raises(AgentCardError, match="larger than"):
            await fetch_and_pin_agent_card(f"{base_url}/big-card")
        with pytest.raises(RuntimeError, match="larger than"):
            await client.send_task(
                _agreement(f"{base_url}/big-answer"),
                ExternalTaskRequest(task_id="t", team_id=TEAM, instructions="hello"),
            )
    finally:
        await runner.cleanup()
