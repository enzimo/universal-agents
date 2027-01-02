"""Bidirectional A2A 1.0 edge adapter with pinned Agent Cards and Protocol 1.2 translation.

Supports:
- Fetching, validating, and SHA-256 digest pinning of external Agent Cards
  (``/.well-known/agent-card.json``; HTTPS required for non-loopback hosts).
- Publishing a scoped, authenticated local Agent Card for approved local teams.
- Outbound A2A 1.0 JSON-RPC 2.0 client (``tasks/send``, ``tasks/get``, ``tasks/cancel``)
  translating A2A task states to Protocol 1 task outcomes and questions.
- Inbound A2A 1.0 HTTP/JSON-RPC 2.0 server authenticating callers against pinned
  ``ExternalPartyAgreement`` bearer tokens, verifying standing team access, ignoring
  untrusted sender fields, and translating into ``origin="outside_agent"`` Protocol 1.2
  ``task.request`` bodies routed strictly to TeamLead.

What an outside peer sends is untrusted in shape and size as well as in content:
- An Agent Card and a JSON-RPC answer are read up to a fixed size and refused past it
  (``AGENT_CARD_MAX_BYTES``, ``A2A_RESPONSE_MAX_BYTES``); aiohttp's ``json()`` and ``text()``
  read a body whole, however large, so the adapter reads the stream itself.
- A field of the wrong JSON type is read as absent, never iterated or indexed.
- A caller's task id becomes the Protocol 1 ``task_id`` only when it is one Protocol 1
  carries (``RecordId``); anything else is refused as invalid params before a task starts.
"""

from __future__ import annotations

import hashlib
import ipaddress
import json
import logging
import re
import secrets
from typing import Any, Awaitable, Callable, Mapping, Optional, Sequence
from urllib.parse import urlparse

import aiohttp
from aiohttp import web
from pydantic import TypeAdapter, ValidationError

from custom_messages.wire.encoding import b64url
from custom_messages.wire.models import RecordId
from external_adapters.base import (
    AdapterProtocol,
    ExternalPartyAgreement,
    ExternalTaskRequest,
    ExternalTaskResult,
    build_outside_agent_task_request,
    check_outside_party_standing_access,
)
from ua_kernel.protocol_features import FEDERATION_INACTIVE_MESSAGE, federation_active

LOGGER = logging.getLogger(__name__)

# Exact bidirectional mapping between A2A 1.0 task states and Protocol 1 states/outcomes.
A2A_TO_UA_STATE: dict[str, str] = {
    "submitted": "queued",
    "working": "running",
    "input-required": "waiting_input",
    "auth-required": "waiting_auth",
    "completed": "completed",
    "failed": "failed",
    "canceled": "cancelled",
    "rejected": "rejected",
}
UA_TO_A2A_STATE: dict[str, str] = {v: k for k, v in A2A_TO_UA_STATE.items()}

# The most that is read from an outside peer. A card is a small description (the inbound
# server takes requests of at most 1 MiB too, aiohttp's default); an answer may carry a
# task's text and artifacts. Fixed, not settings: they bound memory, and a peer that needs
# more sends files another way.
AGENT_CARD_MAX_BYTES = 1024 * 1024
A2A_RESPONSE_MAX_BYTES = 4 * 1024 * 1024
_ERROR_SNIPPET_BYTES = 1024
_ERROR_SNIPPET_CHARS = 200
_READ_CHUNK_BYTES = 64 * 1024
# The media types aiohttp's own ``json()`` accepts: application/json and application/<x>+json.
_JSON_CONTENT_TYPE = re.compile(r"application/(?:[\w.+-]+?\+)?json", re.IGNORECASE)
_RECORD_ID = TypeAdapter(RecordId)
INVALID_TASK_ID_MESSAGE = (
    "Invalid params: 'id' must be a string of 1 to 128 letters, digits, '.', '_', ':', '@' or '-', "
    "starting with a letter or digit"
)


class AgentCardError(ValueError):
    """Raised when an Agent Card is malformed, insecure, or fails digest pinning."""


class _ResponseTooLarge(Exception):
    """A peer's response is larger than the adapter reads."""


async def _read_bounded(resp: aiohttp.ClientResponse, limit: int) -> bytes:
    """The response body, or ``_ResponseTooLarge`` once it passes ``limit`` bytes.

    The declared length refuses an honest oversized body at once; the running
    count covers a body sent in chunks or compressed (the count is of the
    bytes after decompression).
    """

    declared = resp.content_length
    if declared is not None and declared > limit:
        raise _ResponseTooLarge
    chunks: list[bytes] = []
    total = 0
    async for chunk in resp.content.iter_chunked(_READ_CHUNK_BYTES):
        total += len(chunk)
        if total > limit:
            raise _ResponseTooLarge
        chunks.append(chunk)
    return b"".join(chunks)


def _parse_json_response(resp: aiohttp.ClientResponse, raw: bytes) -> Any:
    """``raw`` as JSON; ``ValueError`` when the peer did not send JSON (or nested it past the parser's limit)."""

    content_type = resp.headers.get("Content-Type", "")
    if not _JSON_CONTENT_TYPE.match(content_type.strip()):
        raise ValueError(f"unexpected content type {content_type[:80]!r}")
    try:
        return json.loads(raw)
    except RecursionError as exc:
        raise ValueError("the JSON is nested too deeply") from exc


def _is_loopback_host(host: str) -> bool:
    cleaned = host.strip().lower().strip("[]")
    if cleaned in {"localhost", "127.0.0.1", "::1"}:
        return True
    try:
        return ipaddress.ip_address(cleaned).is_loopback
    except ValueError:
        return False


def _require_https_for_remote_url(url: str, *, label: str = "URL") -> None:
    parsed = urlparse(url)
    if parsed.scheme == "https":
        if not parsed.hostname:
            raise AgentCardError(f"{label} must include a hostname: {url!r}")
        return
    if parsed.scheme == "http" and parsed.hostname and _is_loopback_host(parsed.hostname):
        return
    raise AgentCardError(f"{label} must use https:// for non-loopback hosts (got {url!r}).")


def canonical_agent_card_sha256(card: Mapping[str, Any]) -> str:
    """Compute base64url SHA-256 digest of a canonical JSON Agent Card."""

    raw = json.dumps(card, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return b64url(hashlib.sha256(raw).digest())


def validate_agent_card(card: Mapping[str, Any]) -> dict[str, Any]:
    """Validate required A2A 1.0 Agent Card fields and endpoint transport security."""

    if not isinstance(card, Mapping):
        raise AgentCardError("Agent Card must be a JSON object.")
    name = str(card.get("name", "")).strip()
    url = str(card.get("url", "")).strip()
    version = str(card.get("version", "")).strip()
    if not name or not url or not version:
        raise AgentCardError("Agent Card must include non-empty 'name', 'url', and 'version'.")
    _require_https_for_remote_url(url, label="Agent Card url")
    skills = card.get("skills", [])
    if not isinstance(skills, list):
        raise AgentCardError("Agent Card 'skills' must be a list.")
    return dict(card)


async def fetch_and_pin_agent_card(
    agent_card_url: str,
    *,
    expected_sha256: Optional[str] = None,
    session: Optional[aiohttp.ClientSession] = None,
    timeout_seconds: float = 10.0,
) -> tuple[dict[str, Any], str]:
    """Fetch an external A2A 1.0 Agent Card, validate it, and verify its pinned SHA-256 digest."""

    _require_https_for_remote_url(agent_card_url, label="Agent Card URL")
    owns_session = session is None
    client = session or aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=timeout_seconds))
    try:
        async with client.get(
            agent_card_url,
            headers={"Accept": "application/json"},
            allow_redirects=False,
        ) as resp:
            if resp.status != 200:
                raise AgentCardError(f"Agent Card fetch failed with HTTP {resp.status} from {agent_card_url}.")
            try:
                card_bytes = await _read_bounded(resp, AGENT_CARD_MAX_BYTES)
            except _ResponseTooLarge as exc:
                raise AgentCardError(
                    f"Agent Card from {agent_card_url} is larger than {AGENT_CARD_MAX_BYTES} bytes."
                ) from exc
            try:
                card_raw = _parse_json_response(resp, card_bytes)
            except ValueError as exc:
                raise AgentCardError(f"Agent Card from {agent_card_url} is not valid JSON: {exc}") from exc
    finally:
        if owns_session:
            await client.close()

    card = validate_agent_card(card_raw)
    digest = canonical_agent_card_sha256(card)
    if expected_sha256 is not None and digest != expected_sha256:
        raise AgentCardError(
            f"Pinned Agent Card digest mismatch for {agent_card_url}: expected {expected_sha256}, got {digest}."
        )
    return card, digest


def build_published_agent_card(
    *,
    team_id: str,
    display_name: str,
    endpoint_url: str,
    skills: Sequence[Mapping[str, Any]],
    version: str = "1.0",
    auth_scheme: str = "bearer",
) -> dict[str, Any]:
    """Build a scoped, authenticated A2A 1.0 Agent Card for an externally exposed local team."""

    _require_https_for_remote_url(endpoint_url, label="Published Agent Card endpoint_url")
    return {
        "name": display_name,
        "description": f"Universal Agents team {team_id} A2A 1.0 endpoint.",
        "url": endpoint_url,
        "version": version,
        "protocolVersion": "1.0",
        "capabilities": {
            "streaming": False,
            "pushNotifications": False,
            "stateTransitionHistory": False,
        },
        "authentication": {
            "schemes": [auth_scheme],
        },
        "skills": [dict(s) for s in skills],
    }


def _extract_a2a_text(message_obj: Any) -> str:
    if not isinstance(message_obj, Mapping):
        return ""
    parts = message_obj.get("parts")
    if not isinstance(parts, (list, tuple)):
        return ""
    texts: list[str] = []
    for part in parts:
        if isinstance(part, Mapping) and part.get("type", "text") == "text":
            text = part.get("text")
            if isinstance(text, str) and text:
                texts.append(text)
    return "\n".join(texts).strip()


def _a2a_task_from_result(result: ExternalTaskResult) -> dict[str, Any]:
    a2a_state = UA_TO_A2A_STATE.get(result.state, result.state if result.state in A2A_TO_UA_STATE else "failed")
    status_obj: dict[str, Any] = {"state": a2a_state}
    status_text = result.question or result.answer or result.error or ""
    if status_text:
        status_obj["message"] = {
            "role": "agent",
            "parts": [{"type": "text", "text": status_text}],
        }
    task_obj: dict[str, Any] = {
        "id": result.task_id,
        "status": status_obj,
    }
    if result.artifacts:
        task_obj["artifacts"] = [dict(a) for a in result.artifacts]
    elif result.answer and a2a_state == "completed":
        task_obj["artifacts"] = [
            {"name": "answer", "parts": [{"type": "text", "text": result.answer}]}
        ]
    return task_obj


def _result_from_a2a_task(task_obj: Mapping[str, Any]) -> ExternalTaskResult:
    if not isinstance(task_obj, Mapping):
        return ExternalTaskResult(task_id="", state="failed", error="Malformed A2A task result.")
    task_id = str(task_obj.get("id", ""))
    raw_status = task_obj.get("status")
    status = raw_status if isinstance(raw_status, Mapping) else {}
    raw_state = str(status.get("state", "failed"))
    ua_state = A2A_TO_UA_STATE.get(raw_state, "failed")
    msg_text = _extract_a2a_text(status.get("message"))
    raw_artifacts = task_obj.get("artifacts")
    artifacts = (
        tuple(dict(a) for a in raw_artifacts if isinstance(a, Mapping))
        if isinstance(raw_artifacts, (list, tuple))
        else ()
    )
    answer = ""
    if artifacts:
        art_texts = [_extract_a2a_text(a) for a in artifacts]
        answer = "\n".join(t for t in art_texts if t)
    if not answer and ua_state == "completed":
        answer = msg_text
    question = msg_text if ua_state in {"waiting_input", "waiting_auth"} else None
    error = msg_text if ua_state in {"failed", "rejected", "cancelled"} else None
    return ExternalTaskResult(
        task_id=task_id,
        state=ua_state,
        answer=answer,
        error=error,
        artifacts=artifacts,
        question=question,
    )


InboundTaskHandler = Callable[[ExternalPartyAgreement, str, dict[str, Any]], Awaitable[ExternalTaskResult]]
InboundCancelHandler = Callable[[ExternalPartyAgreement, str, str], Awaitable[ExternalTaskResult]]


def _inbound_task_id(raw: Any) -> str | None:
    """The Protocol 1 task id of an inbound task: the caller's when it fits, a new one when none was sent.

    None for an id Protocol 1 cannot carry. The id becomes ``task_id`` and
    ``root_task_id`` of the ``task.request`` and the key the task is kept
    under, so it is checked here: an object, a number or an overlong string
    was otherwise turned into text and handed on, to fail later at the wire.
    """

    if raw is None or raw == "":
        return f"a2a_{secrets.token_hex(8)}"
    if not isinstance(raw, str):
        return None
    try:
        return _RECORD_ID.validate_python(raw)
    except ValidationError:
        return None


def _default_agreement_team(agreement: ExternalPartyAgreement) -> str:
    return next(iter(sorted(agreement.teams)), "")


class A2AEdgeAdapter:
    """Bidirectional A2A 1.0 edge adapter implementing ``ExternalTeamAdapter``."""

    protocol: AdapterProtocol = "a2a"

    def __init__(
        self,
        *,
        agreements: Optional[Mapping[str, ExternalPartyAgreement]] = None,
        published_card: Optional[Mapping[str, Any]] = None,
        lead_agent_id: str = "lead",
        default_team_id: str = "",
        on_inbound_task: Optional[InboundTaskHandler] = None,
        on_inbound_cancel: Optional[InboundCancelHandler] = None,
        verify_card_on_outbound: bool = True,
        timeout_seconds: float = 15.0,
    ) -> None:
        self._agreements: dict[str, ExternalPartyAgreement] = dict(agreements or {})
        self._published_card = dict(published_card) if published_card is not None else None
        self._lead_agent_id = lead_agent_id
        self._default_team_id = default_team_id
        self._on_inbound_task = on_inbound_task
        self._on_inbound_cancel = on_inbound_cancel
        self._verify_card_on_outbound = verify_card_on_outbound
        self._timeout = float(timeout_seconds)
        self._tasks: dict[tuple[str, str], ExternalTaskResult] = {}

    def register_agreement(self, agreement: ExternalPartyAgreement) -> None:
        self._agreements[agreement.peer_id] = agreement

    # -- Outbound A2A 1.0 client -----------------------------------------------------------------

    async def _outbound_rpc(
        self,
        agreement: ExternalPartyAgreement,
        *,
        team_id: str,
        method: str,
        params: Mapping[str, Any],
        session: Optional[aiohttp.ClientSession] = None,
    ) -> ExternalTaskResult:
        if not federation_active():
            LOGGER.warning(
                "Refusing outbound A2A request while Protocol 1.2 federation is inactive. "
                "event=federation_traffic_inactive peer_id=%s method=%s",
                agreement.peer_id,
                method,
            )
            raise PermissionError(FEDERATION_INACTIVE_MESSAGE)
        if not agreement.allows_outbound(team_id):
            raise PermissionError(
                f"External peer {agreement.peer_id!r} is not authorized for outbound work from team {team_id!r}."
            )
        owns_session = session is None
        client = session or aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=self._timeout))
        try:
            endpoint = agreement.endpoint_url
            if self._verify_card_on_outbound and agreement.agent_card_url:
                card, _digest = await fetch_and_pin_agent_card(
                    agreement.agent_card_url,
                    expected_sha256=agreement.agent_card_sha256,
                    session=client,
                    timeout_seconds=self._timeout,
                )
                endpoint = endpoint or str(card["url"])
            if not endpoint:
                raise AgentCardError(f"No A2A endpoint URL available for peer {agreement.peer_id!r}.")
            _require_https_for_remote_url(endpoint, label="A2A endpoint")
            headers = {"Content-Type": "application/json", "Accept": "application/json"}
            if agreement.outbound_bearer_token:
                headers["Authorization"] = f"Bearer {agreement.outbound_bearer_token}"
            rpc_body = {
                "jsonrpc": "2.0",
                "id": f"rpc_{secrets.token_hex(6)}",
                "method": method,
                "params": dict(params),
            }
            async with client.post(
                endpoint,
                json=rpc_body,
                headers=headers,
                allow_redirects=False,
            ) as resp:
                if resp.status >= 300:
                    snippet = (await resp.content.read(_ERROR_SNIPPET_BYTES)).decode("utf-8", errors="replace")
                    raise RuntimeError(
                        f"A2A {method} failed with HTTP {resp.status}: {snippet[:_ERROR_SNIPPET_CHARS]}"
                    )
                try:
                    payload = _parse_json_response(resp, await _read_bounded(resp, A2A_RESPONSE_MAX_BYTES))
                except _ResponseTooLarge as exc:
                    raise RuntimeError(
                        f"A2A {method} returned a response larger than {A2A_RESPONSE_MAX_BYTES} bytes."
                    ) from exc
                except ValueError as exc:
                    raise RuntimeError(f"A2A {method} returned a response that is not valid JSON: {exc}") from exc
            if not isinstance(payload, Mapping):
                raise RuntimeError(f"A2A {method} returned non-object JSON payload.")
            if "error" in payload and payload["error"] is not None:
                err = payload["error"]
                err_msg = err.get("message", err) if isinstance(err, Mapping) else err
                return ExternalTaskResult(
                    task_id=str(params.get("id", "")),
                    state="rejected",
                    error=str(err_msg),
                )
            raw_result = payload.get("result")
            return _result_from_a2a_task(raw_result if isinstance(raw_result, Mapping) else {})
        finally:
            if owns_session:
                await client.close()

    async def send_task(
        self,
        agreement: ExternalPartyAgreement,
        request: ExternalTaskRequest,
        *,
        session: Optional[aiohttp.ClientSession] = None,
    ) -> ExternalTaskResult:
        return await self._outbound_rpc(
            agreement,
            team_id=request.team_id,
            method="tasks/send",
            params={
                "id": request.task_id,
                "message": {
                    "role": "user",
                    "parts": [{"type": "text", "text": request.instructions}],
                },
                "metadata": dict(request.metadata),
            },
            session=session,
        )

    async def get_task(
        self,
        agreement: ExternalPartyAgreement,
        task_id: str,
        *,
        team_id: Optional[str] = None,
        session: Optional[aiohttp.ClientSession] = None,
    ) -> ExternalTaskResult:
        effective_team = team_id or _default_agreement_team(agreement) or self._default_team_id
        return await self._outbound_rpc(
            agreement,
            team_id=effective_team,
            method="tasks/get",
            params={"id": task_id},
            session=session,
        )

    async def cancel_task(
        self,
        agreement: ExternalPartyAgreement,
        task_id: str,
        *,
        team_id: Optional[str] = None,
        session: Optional[aiohttp.ClientSession] = None,
    ) -> ExternalTaskResult:
        effective_team = team_id or _default_agreement_team(agreement) or self._default_team_id
        return await self._outbound_rpc(
            agreement,
            team_id=effective_team,
            method="tasks/cancel",
            params={"id": task_id},
            session=session,
        )

    # -- Inbound A2A 1.0 HTTP/JSON-RPC 2.0 server ------------------------------------------------

    def _authenticate_inbound(self, request: web.Request) -> ExternalPartyAgreement:
        auth_header = request.headers.get("Authorization", "")
        if not auth_header.startswith("Bearer "):
            raise web.HTTPUnauthorized(text="Bearer token required for A2A endpoint.")
        token = auth_header[len("Bearer ") :].strip()
        for agreement in self._agreements.values():
            if agreement.verify_inbound_token(token):
                return agreement
        raise web.HTTPUnauthorized(text="Invalid A2A bearer token.")

    async def handle_agent_card(self, _request: web.Request) -> web.Response:
        if self._published_card is None:
            raise web.HTTPNotFound(text="No published Agent Card configured.")
        return web.json_response(self._published_card)

    async def handle_rpc(self, request: web.Request) -> web.Response:
        if not federation_active():
            LOGGER.warning(
                "Refusing inbound A2A request while Protocol 1.2 federation is inactive. "
                "event=federation_traffic_inactive"
            )
            return web.json_response(
                {"jsonrpc": "2.0", "id": None, "error": {"code": -32003, "message": FEDERATION_INACTIVE_MESSAGE}},
                status=403,
            )
        agreement = self._authenticate_inbound(request)
        try:
            payload = await request.json()
        except Exception:
            return web.json_response(
                {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "Invalid JSON"}},
                status=400,
            )
        if not isinstance(payload, Mapping):
            return web.json_response(
                {
                    "jsonrpc": "2.0",
                    "id": None,
                    "error": {"code": -32600, "message": "Invalid Request: body must be a JSON object"},
                },
                status=400,
            )
        rpc_id = payload.get("id")
        method = str(payload.get("method", ""))
        raw_params = payload.get("params")
        if raw_params is None:
            params: Mapping[str, Any] = {}
        elif isinstance(raw_params, Mapping):
            params = raw_params
        else:
            return web.json_response(
                {
                    "jsonrpc": "2.0",
                    "id": rpc_id,
                    "error": {"code": -32602, "message": "Invalid params: must be a JSON object"},
                },
                status=400,
            )
        team_id = str(request.headers.get("X-UA-Team") or self._default_team_id or _default_agreement_team(agreement))

        access_err = check_outside_party_standing_access(agreement, team_id=team_id)
        if access_err is not None:
            return web.json_response(
                {"jsonrpc": "2.0", "id": rpc_id, "error": {"code": -32003, "message": access_err}},
                status=403,
            )

        if method == "tasks/send":
            task_id = _inbound_task_id(params.get("id"))
            if task_id is None:
                return web.json_response(
                    {"jsonrpc": "2.0", "id": rpc_id, "error": {"code": -32602, "message": INVALID_TASK_ID_MESSAGE}},
                    status=400,
                )
            instructions = _extract_a2a_text(params.get("message"))
            if not instructions:
                return web.json_response(
                    {"jsonrpc": "2.0", "id": rpc_id, "error": {"code": -32602, "message": "Empty message text"}},
                    status=400,
                )
            # Build Protocol 1.2 task.request strictly from the verified agreement — untrusted payload
            # origin/person/outside_party fields are never consulted!
            p1_body = build_outside_agent_task_request(
                agreement=agreement,
                task_id=task_id,
                lead_agent_id=self._lead_agent_id,
                instructions=instructions,
                reply_edge_id=agreement.adapter_id,
            )
            if self._on_inbound_task is None:
                result = ExternalTaskResult(task_id=task_id, state="queued")
            else:
                result = await self._on_inbound_task(agreement, team_id, p1_body)
            self._tasks[(agreement.peer_id, task_id)] = result
            return web.json_response({"jsonrpc": "2.0", "id": rpc_id, "result": _a2a_task_from_result(result)})

        if method == "tasks/get":
            task_id = str(params.get("id", ""))
            result = self._tasks.get((agreement.peer_id, task_id))
            if result is None:
                return web.json_response(
                    {"jsonrpc": "2.0", "id": rpc_id, "error": {"code": -32004, "message": "Task not found"}},
                    status=404,
                )
            return web.json_response({"jsonrpc": "2.0", "id": rpc_id, "result": _a2a_task_from_result(result)})

        if method == "tasks/cancel":
            task_id = str(params.get("id", ""))
            existing = self._tasks.get((agreement.peer_id, task_id))
            if existing is None:
                return web.json_response(
                    {"jsonrpc": "2.0", "id": rpc_id, "error": {"code": -32004, "message": "Task not found"}},
                    status=404,
                )
            if self._on_inbound_cancel is not None:
                result = await self._on_inbound_cancel(agreement, team_id, task_id)
            else:
                result = ExternalTaskResult(task_id=task_id, state="cancelled", error="Cancelled by caller")
            self._tasks[(agreement.peer_id, task_id)] = result
            return web.json_response({"jsonrpc": "2.0", "id": rpc_id, "result": _a2a_task_from_result(result)})

        return web.json_response(
            {"jsonrpc": "2.0", "id": rpc_id, "error": {"code": -32601, "message": f"Unknown method {method!r}"}},
            status=404,
        )

    def create_aiohttp_app(self) -> web.Application:
        app = web.Application()
        app.router.add_get("/.well-known/agent-card.json", self.handle_agent_card)
        app.router.add_post("/a2a", self.handle_rpc)
        return app


__all__ = [
    "A2AEdgeAdapter",
    "A2A_TO_UA_STATE",
    "AgentCardError",
    "InboundCancelHandler",
    "InboundTaskHandler",
    "UA_TO_A2A_STATE",
    "build_published_agent_card",
    "canonical_agent_card_sha256",
    "fetch_and_pin_agent_card",
    "validate_agent_card",
]
