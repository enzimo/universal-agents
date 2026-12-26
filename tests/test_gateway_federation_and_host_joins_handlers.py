"""Regression tests for WebsiteFederationHandlers, WebsiteHostJoinsHandlers, and WebsiteWorkflowHandlers."""

from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from aiohttp import web
from aiohttp.test_utils import make_mocked_request

from access_control.entities import PersonPrincipal
from assistant_gateway.interactive_apps.website_handlers.federation import (
    WebsiteFederationHandlers,
)
from assistant_gateway.interactive_apps.website_handlers.host_joins import (
    WebsiteHostJoinsHandlers,
)
from assistant_gateway.interactive_apps.website_handlers.workflows import (
    WebsiteWorkflowHandlers,
)


async def _real_json_payload(request: web.Request) -> dict[str, object]:
    try:
        payload = await request.json()
    except Exception as exc:
        raise web.HTTPBadRequest(text="Request body must be JSON.") from exc
    if not isinstance(payload, dict):
        raise web.HTTPBadRequest(text="Request body must be a JSON object.")
    return payload


def _signed_in_ops(person_id: str) -> SimpleNamespace:
    session = SimpleNamespace(canonical_user_id=person_id)
    return SimpleNamespace(
        _json_payload=_real_json_payload,
        _permission_json_response=lambda payload, *, status=200: web.json_response(
            payload,
            status=status,
            headers={"Cache-Control": "no-store", "Pragma": "no-cache"},
        ),
        _require_permission_browser_session=lambda _req: session,
        _require_permission_write_authority=lambda _req: session,
    )


def _request_with_body(
    method: str,
    path: str,
    body: bytes,
    *,
    match_info: dict[str, str] | None = None,
) -> web.Request:
    request = make_mocked_request(method, path, match_info=match_info or {})
    request.read = AsyncMock(return_value=body)  # type: ignore[method-assign]

    async def _json() -> object:
        return json.loads(body.decode("utf-8"))

    request.json = _json  # type: ignore[method-assign]
    return request


@pytest.mark.asyncio
async def test_federation_handlers_resolve_admin_via_access_inbox_person_and_use_operations_json_payload() -> None:
    people = {
        "p-admin": PersonPrincipal("p-admin", "team-1", ("admin",)),
        "p-member": PersonPrincipal("p-member", "team-1", ("member",)),
    }
    application = SimpleNamespace(
        access_inbox=SimpleNamespace(person=lambda pid: people.get(pid)),
    )
    client = SimpleNamespace(
        list_team_links=AsyncMock(return_value={"outcome": "ok", "links": []}),
        set_team_link=AsyncMock(return_value={"outcome": "ok", "link": {"from_team": "a", "to_team": "b"}}),
        revoke_team_link=AsyncMock(return_value={"outcome": "ok"}),
        list_pairings=AsyncMock(return_value={"outcome": "ok", "pairings": []}),
    )

    # Active admin succeeds without passing is_admin_fn.
    admin_handlers = WebsiteFederationHandlers(
        application=application,
        operations=_signed_in_ops("p-admin"),
        authority_client_fn=lambda: client,
    )
    list_resp = await admin_handlers.list_team_links(
        make_mocked_request("GET", "/api/web-chat/team-links")
    )
    assert list_resp.status == 200
    assert list_resp.headers["Cache-Control"] == "no-store"

    set_req = _request_with_body(
        "POST",
        "/api/web-chat/team-links",
        json.dumps(
            {
                "from_team": "team_a",
                "to_team": "team_b",
                "kinds": ["work"],
                "ttl_seconds": 3600,
            }
        ).encode(),
    )
    set_resp = await admin_handlers.set_team_link(set_req)
    assert set_resp.status == 200
    assert set_resp.headers["Cache-Control"] == "no-store"
    client.set_team_link.assert_awaited_once()

    # Non-admin and inactive/unknown person (access_inbox.person returns None) get 403.
    for non_admin_id in ("p-member", "p-inactive"):
        non_admin_handlers = WebsiteFederationHandlers(
            application=application,
            operations=_signed_in_ops(non_admin_id),
            authority_client_fn=lambda: client,
        )
        with pytest.raises(web.HTTPForbidden):
            await non_admin_handlers.list_team_links(
                make_mocked_request("GET", "/api/web-chat/team-links")
            )


@pytest.mark.asyncio
async def test_federation_handlers_reject_invalid_json_unicode_limit_bad_ttl_and_non_list_kinds() -> None:
    application = SimpleNamespace(
        access_inbox=SimpleNamespace(
            person=lambda pid: PersonPrincipal(pid, "team-1", ("owner",))
        ),
    )
    client = SimpleNamespace(
        list_pairings=AsyncMock(return_value={"outcome": "ok", "pairings": []}),
        set_team_link=AsyncMock(return_value={"outcome": "ok"}),
    )
    handlers = WebsiteFederationHandlers(
        application=application,
        operations=_signed_in_ops("p-owner"),
        authority_client_fn=lambda: client,
    )

    with pytest.raises(web.HTTPBadRequest):
        await handlers.list_pairings(
            make_mocked_request("GET", "/api/web-chat/federation/pairings?limit=\u00b2")
        )

    for bad_body in (
        b"{not-json",
        json.dumps({"from_team": "a", "to_team": "b", "kinds": "work"}).encode(),
        json.dumps({"from_team": "a", "to_team": "b", "kinds": ["work"], "ttl_seconds": True}).encode(),
        json.dumps({"from_team": "a", "to_team": "b", "kinds": ["work"], "ttl_seconds": 0}).encode(),
        json.dumps({"from_team": "a", "to_team": "b", "kinds": ["work"], "ttl_seconds": "abc"}).encode(),
    ):
        with pytest.raises(web.HTTPBadRequest):
            await handlers.set_team_link(
                _request_with_body("POST", "/api/web-chat/team-links", bad_body)
            )
    client.set_team_link.assert_not_awaited()


@pytest.mark.asyncio
async def test_host_joins_handlers_resolve_admin_via_access_inbox_person_and_validate_bodies(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    people = {
        "p-admin": PersonPrincipal("p-admin", "team-1", ("admin",)),
        "p-member": PersonPrincipal("p-member", "team-1", ("member",)),
    }
    application = SimpleNamespace(
        access_inbox=SimpleNamespace(person=lambda pid: people.get(pid)),
    )
    client = SimpleNamespace(
        list_joins=AsyncMock(return_value={"outcome": "ok", "joins": []}),
        retire_host=AsyncMock(return_value={"outcome": "ok"}),
        create_invite=AsyncMock(return_value={"outcome": "ok"}),
    )

    admin_handlers = WebsiteHostJoinsHandlers(
        application=application,
        operations=_signed_in_ops("p-admin"),
        authority_client_fn=lambda: client,
    )
    assert (
        await admin_handlers.list_joins(make_mocked_request("GET", "/api/web-chat/host-joins"))
    ).status == 200

    # Malformed JSON returns 400 (not 500).
    with pytest.raises(web.HTTPBadRequest):
        await admin_handlers.decide_join(
            _request_with_body(
                "POST",
                "/api/web-chat/host-joins/join_1/decision",
                b"not-json",
                match_info={"join_id": "join_1"},
            )
        )

    # Empty body on retire_host succeeds with default reason, malformed JSON returns 400.
    empty_retire = _request_with_body(
        "POST",
        "/api/web-chat/hosts/rt-1/retire",
        b"",
        match_info={"runtime": "rt-1"},
    )
    retire_resp = await admin_handlers.retire_host(empty_retire)
    assert retire_resp.status == 200
    client.retire_host.assert_awaited_once_with(
        runtime="rt-1", reason="decommissioned", actor_person_id="p-admin"
    )
    with pytest.raises(web.HTTPBadRequest):
        await admin_handlers.retire_host(
            _request_with_body(
                "POST",
                "/api/web-chat/hosts/rt-1/retire",
                b"{bad",
                match_info={"runtime": "rt-1"},
            )
        )

    # When remote_hosts_active is enabled, invalid ttl_seconds returns 400 instead of 500.
    monkeypatch.setattr(
        "assistant_gateway.interactive_apps.website_handlers.host_joins.remote_hosts_active",
        lambda: True,
    )
    for bad_ttl in (True, 0, -5, "soon", "\u00b2"):
        with pytest.raises(web.HTTPBadRequest):
            await admin_handlers.create_invite(
                _request_with_body(
                    "POST",
                    "/api/web-chat/host-invites",
                    json.dumps({"scope": {"teams": ["team-1"]}, "ttl_seconds": bad_ttl}).encode(),
                )
            )
    client.create_invite.assert_not_awaited()

    # Non-admin and unknown person get 403.
    for non_admin_id in ("p-member", "p-unknown"):
        non_admin_handlers = WebsiteHostJoinsHandlers(
            application=application,
            operations=_signed_in_ops(non_admin_id),
            authority_client_fn=lambda: client,
        )
        with pytest.raises(web.HTTPForbidden):
            await non_admin_handlers.list_joins(
                make_mocked_request("GET", "/api/web-chat/host-joins")
            )


@pytest.mark.asyncio
async def test_workflow_handlers_reject_invalid_offsets_with_400_instead_of_500() -> None:
    application = SimpleNamespace(
        workflows=SimpleNamespace(
            list=lambda **_kwargs: {"workflows": []},
            read=AsyncMock(return_value={"workflow": {"source_session_key": "s", "source_correlation_id": "c"}}),
        ),
        transcripts=SimpleNamespace(list_credential_actions=lambda **_kwargs: []),
    )
    handlers = WebsiteWorkflowHandlers(
        application=application,
        operations=_signed_in_ops("p-user"),
    )

    for query in ("offset=abc", "offset=-1", "offset=\u00b2"):
        with pytest.raises(web.HTTPBadRequest):
            await handlers.handle(make_mocked_request("GET", f"/api/web-chat/workflows?{query}"))

    for query in ("event_offset=abc", "event_offset=-2", "event_offset=\u00b2"):
        with pytest.raises(web.HTTPBadRequest):
            await handlers.handle(
                make_mocked_request(
                    "GET",
                    f"/api/web-chat/workflows/wf-1?{query}",
                    match_info={"workflow_id": "wf-1"},
                )
            )
