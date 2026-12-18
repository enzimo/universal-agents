"""The Web Chat Knowledge page's gateway side: routes, browser checks and refusals.

Reads need the signed-in session and the person's own Web Chat thread; changes
also need the CSRF header, the page's own origin and same-origin fetch
metadata. The browser never names a person: the gateway sends the signed-in
person's reference, names editors, and never sends person ids or references to
the browser. The team services' refusals keep their codes, plain words and
review flags.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from types import SimpleNamespace

import pytest
from aiohttp.test_utils import TestClient, TestServer

from assistant_gateway.application.knowledge_pages import (
    TEAM_MEMBER_LABEL,
    YOU_LABEL,
    GatewayKnowledgePages,
)
from custom_messages.wire.sizes import INLINE_TEXT_MAX_CHARS
from custom_transport.protocol1.blobs import BlobOwner, sha256_unpadded
from assistant_gateway.application.team_commands import (
    GatewayTeamCommandService,
    PersonCopyNotCurrent,
    TeamCommandRefused,
    TeamServicesNoAnswer,
)
from ua_kernel.team_services_errors import TeamServicesUnavailable
from assistant_gateway.interactive_apps.website_handlers.knowledge import (
    CHANGE_UNKNOWN_TEXT,
    READ_FAILED_TEXT,
    REQUEST_REFUSED_TEXT,
    TEAM_SERVICES_SILENT_READ_TEXT,
    TEAM_SERVICES_SILENT_TEXT,
)
from assistant_gateway.store import GatewayStateStore
from tests.test_gateway_website_app import (
    InternalWebsiteInteractiveApp,
    _config,
    _UserTokenStatefulFakeGateway,
)

SESSION_KEY = "website:web-chat:knowledge"
OTHER_SESSION_KEY = "website:web-chat:someone-else"
REFERENCES = {
    "user_alpha": "p-alpha00000000000000001",
    "user_beta": "p-beta000000000000000002",
    "user_gamma": "p-gamma00000000000000003",
}


class _InMemoryBlobStore:
    """Deterministic in-memory ``BlobStore`` for gateway HTTP tests."""

    def __init__(self) -> None:
        self.objects: dict[str, bytes] = {}
        self.owners: list[BlobOwner] = []

    async def put(self, data: bytes, *, media_type: str, owner: BlobOwner, name: str | None = None) -> dict:
        payload = bytes(data)
        digest = sha256_unpadded(payload)
        self.objects[digest] = payload
        self.owners.append(owner)
        ref = {"sha256": digest, "size": len(payload), "media_type": media_type}
        if name is not None:
            ref["name"] = name
        return ref

    async def get(self, ref: dict, *, max_bytes: int | None = None) -> bytes:
        raw = self.objects[str(ref["sha256"])]
        assert max_bytes is None or len(raw) <= max_bytes
        return raw


class _TeamServices:
    """Stands in for the team services: records each command and answers with ``reply``."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, dict, str]] = []
        self.reply: dict = {"outcome": "ok", "pages": [], "total": 0}
        # Raised instead of answering: the team services refused the request itself or did not answer.
        self.error: Exception | None = None
        # Answered in turn before ``reply``, for lists that come in parts.
        self.replies: list[dict] = []

    async def command(self, kind: str, body: dict, *, person_ref: str, request_id: str) -> dict:
        assert body["request_id"] == request_id
        self.calls.append((kind, body, person_ref))
        if self.error is not None:
            raise self.error
        return self.replies.pop(0) if self.replies else self.reply

    def refuse(self, outcome: str, message: str, **fields) -> None:
        self.reply = {"outcome": outcome, "message": message, **fields}


class _References:
    def person_ref(self, person_id: str) -> str | None:
        return REFERENCES.get(person_id)

    def person_id(self, person_ref: str) -> str | None:
        return next((person for person, reference in REFERENCES.items() if reference == person_ref), None)


def _page(editor: dict) -> dict:
    return {
        "type": "inline", "space": "team", "page": "deploys", "title": "Deploys", "page_type": "how-to",
        "summary": "", "tags": [], "status": "active", "seen_version": "2", "updated_at": "2026-10-10T12:00:00.000Z",
        "content": {"type": "inline", "text": "Deploy on Tuesdays."}, "created_at": "2026-10-09T12:00:00.000Z",
        "updated_by": editor, "backlinks": [], "open_notes": [], "pending_contributions": [], "links": [],
    }


@pytest.fixture
def site(tmp_path: Path):
    config = _config(tmp_path)
    config.interactive_apps.internal_website.web_chat_enabled = True
    store = GatewayStateStore(str(tmp_path / "gateway.db"))
    gateway = _UserTokenStatefulFakeGateway(store)
    for key, owner in ((SESSION_KEY, "user_alpha"), (OTHER_SESSION_KEY, "user_beta")):
        store.create_session(
            session_key=key, conversation_id="conv_" + owner, manager_agent_id="manager_1",
            channel_name="website", user_id=owner, chat_id="web-chat", owner_canonical_user_id=owner,
        )
    team = _TeamServices()
    blobs = _InMemoryBlobStore()
    names = {"user_beta": "Beatrix", "user_gamma": "user_gamma"}
    references = _References()
    gateway.knowledge = GatewayKnowledgePages(
        team_commands=GatewayTeamCommandService(team_services=team, references=references, request_ids=lambda: "cmd-1"),
        references=references, display_name=lambda pid: names.get(pid, pid), enabled=True, blobs=blobs,
    )
    app = InternalWebsiteInteractiveApp(config, gateway=gateway, bridge=SimpleNamespace())
    return SimpleNamespace(app=app, team=team, gateway=gateway, blobs=blobs)


async def _signed_in(client: TestClient) -> dict[str, str]:
    auth = await client.post("/api/web-chat/auth", json={"token": "ua_user_token"})
    assert auth.status == 200
    return {
        "Origin": str(client.make_url("/")).rstrip("/"),
        "Sec-Fetch-Site": "same-origin",
        "X-UA-Permission-CSRF": (await auth.json())["permission_csrf_token"],
    }


@pytest.mark.asyncio
async def test_reads_need_the_session_and_the_persons_own_thread(site) -> None:
    async with TestClient(TestServer(site.app.build_app())) as client:
        signed_out = await client.get(f"/api/web-chat/knowledge/pages?session_key={SESSION_KEY}")
        signed_out_access = await client.get("/api/web-chat/knowledge/access")
        await _signed_in(client)
        access = await client.get("/api/web-chat/knowledge/access")
        access_payload = await access.json()
        listed = await client.get(
            f"/api/web-chat/knowledge/pages?session_key={SESSION_KEY}&space=personal&status=archived&query=deploy&offset=20"
        )
        someone_elses = await client.get(f"/api/web-chat/knowledge/pages?session_key={OTHER_SESSION_KEY}")
        no_thread = await client.get("/api/web-chat/knowledge/pages")

    assert (signed_out.status, signed_out_access.status) == (401, 401)
    assert access_payload["enabled"] is True
    assert access.headers["Cache-Control"] == "no-store"
    assert listed.status == 200
    assert (someone_elses.status, no_thread.status) == (404, 400)
    [(kind, body, person_ref)] = site.team.calls
    assert kind == "knowledge.list" and person_ref == REFERENCES["user_alpha"]
    assert (body["space"], body["status"], body["query"], body["offset"]) == ("personal", "archived", "deploy", 20)


@pytest.mark.asyncio
async def test_changes_need_csrf_origin_and_same_origin_fetch(site) -> None:
    async with TestClient(TestServer(site.app.build_app())) as client:
        headers = await _signed_in(client)
        body = {"session_key": SESSION_KEY, "title": "Deploys", "body": "Deploy on Tuesdays."}
        path = "/api/web-chat/knowledge/pages/team"
        no_csrf = await client.post(path, json=body, headers={**headers, "X-UA-Permission-CSRF": ""})
        other_origin = await client.post(path, json=body, headers={**headers, "Origin": "https://evil.example"})
        cross_site = await client.post(path, json=body, headers={**headers, "Sec-Fetch-Site": "cross-site"})
        assert site.team.calls == []
        created = await client.post(
            path, headers=headers,
            json={**body, "base_revision": 7, "person_id": "user_beta", "canonical_user_id": "user_beta"},
        )
        noted = await client.post(
            "/api/web-chat/knowledge/pages/team/deploys/notes", headers=headers,
            json={"session_key": SESSION_KEY, "note": "Check the freeze calendar.", "confirm_review": True},
        )
        unknown = await client.post(
            "/api/web-chat/knowledge/pages/team/deploys/delete", headers=headers, json={"session_key": SESSION_KEY}
        )

    assert (no_csrf.status, other_origin.status, cross_site.status) == (403, 403, 403)
    assert (created.status, noted.status, unknown.status) == (200, 200, 404)
    (create_kind, create, create_person), (note_kind, note, _) = site.team.calls
    # A new page is always a creation (no version), and the body cannot name a person.
    assert (create_kind, create["space"], create["title"], "seen_version" in create) == (
        "knowledge.write", "team", "Deploys", False,
    )
    assert create_person == REFERENCES["user_alpha"] and "user_beta" not in json.dumps(create)
    assert (note_kind, note["page"], note["note"]["text"], note["confirm_review"]) == (
        "knowledge.add_note", "deploys", "Check the freeze calendar.", True,
    )


@pytest.mark.asyncio
async def test_a_publish_may_name_the_new_page_but_a_page_save_keeps_its_address(site) -> None:
    async with TestClient(TestServer(site.app.build_app())) as client:
        headers = await _signed_in(client)
        named = await client.post(
            "/api/web-chat/knowledge/contributions/kc_1/publish", headers=headers,
            json={"session_key": SESSION_KEY, "page": "on-call-rota", "edited": True, "title": "On-call"},
        )
        unnamed = await client.post(
            "/api/web-chat/knowledge/contributions/kc_2/publish", headers=headers, json={"session_key": SESSION_KEY},
        )
        saved = await client.post(
            "/api/web-chat/knowledge/pages/team/deploys/save", headers=headers,
            json={"session_key": SESSION_KEY, "page": "elsewhere", "body": "Deploy on Tuesdays.", "base_revision": 2},
        )

    assert (named.status, unnamed.status, saved.status) == (200, 200, 200)
    (named_kind, named_body, _), (_, unnamed_body, _), (_, saved_body, _) = site.team.calls
    assert (named_kind, named_body["contribution_id"], named_body["page"]) == (
        "knowledge.publish_contribution", "kc_1", "on-call-rota",
    )
    # Without a name the team services keep the proposed one (KnowledgeService.publish_contribution).
    assert "page" not in unnamed_body
    assert saved_body["page"] == "deploys"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("error", "change", "message"),
    [
        (TeamCommandRefused("knowledge.add_note", "handler_failed"), True, CHANGE_UNKNOWN_TEXT),
        (TeamCommandRefused("knowledge.list", "handler_failed"), False, READ_FAILED_TEXT),
        (TeamCommandRefused("knowledge.add_note", "revocations_not_current"), True, REQUEST_REFUSED_TEXT),
        (TeamServicesNoAnswer("The team services did not answer in time."), True, TEAM_SERVICES_SILENT_TEXT),
        (TeamServicesNoAnswer("The team services did not answer in time."), False, TEAM_SERVICES_SILENT_READ_TEXT),
        (PersonCopyNotCurrent(), True, str(PersonCopyNotCurrent())),
        (TeamServicesUnavailable("You are not a member of this team, so the command was not sent."), True,
         "You are not a member of this team, so the command was not sent."),
    ],
    ids=["change-handler-failed", "read-handler-failed", "change-refused", "change-unanswered", "read-unanswered",
         "copy-not-current", "not-a-member"],
)
async def test_a_refused_or_unanswered_request_is_explained_in_plain_words(site, caplog, error, change, message) -> None:
    """``handler_failed`` leaves a change's result unknown; other refusals came before anything ran."""

    site.team.error = error
    async with TestClient(TestServer(site.app.build_app())) as client:
        headers = await _signed_in(client)
        with caplog.at_level(logging.WARNING):
            if change:
                response = await client.post("/api/web-chat/knowledge/pages/team/deploys/notes", headers=headers,
                                             json={"session_key": SESSION_KEY, "note": "Check the calendar."})
            else:
                response = await client.get(f"/api/web-chat/knowledge/pages?session_key={SESSION_KEY}")
        payload = await response.json()

    assert response.status == 503
    assert payload["error"] == {"code": "runtime_error", "message": message}
    # The internal code reaches the log, not the person.
    code = getattr(error, "code", None)
    if code is not None:
        assert code not in payload["error"]["message"] and f"code={code}" in caplog.text


@pytest.mark.asyncio
async def test_an_offset_past_the_contracts_limit_is_refused_before_sending(site) -> None:
    async with TestClient(TestServer(site.app.build_app())) as client:
        await _signed_in(client)
        last = await client.get(f"/api/web-chat/knowledge/pages?session_key={SESSION_KEY}&offset=100000")
        past = await client.get(f"/api/web-chat/knowledge/pages?session_key={SESSION_KEY}&offset=100001")
        past_payload = await past.json()

    assert (last.status, past.status, past_payload["error"]["code"]) == (200, 400, "invalid_request")
    assert [body["offset"] for _kind, body, _person in site.team.calls] == [100000]


@pytest.mark.asyncio
async def test_a_list_that_comes_in_parts_reaches_the_browser_whole(site) -> None:
    def summary(number: int) -> dict:
        return {"space": "team", "page": f"page-{number:02d}", "title": f"Page {number}", "page_type": "reference",
                "summary": "", "tags": [], "status": "active", "seen_version": "1",
                "updated_at": "2026-10-10T12:00:00.000Z"}

    site.team.replies = [
        {"outcome": "ok", "pages": [summary(n) for n in range(0, 8)], "total": 25, "next_offset": 8},
        {"outcome": "ok", "pages": [summary(n) for n in range(8, 20)], "total": 25, "next_offset": 20},
    ]
    async with TestClient(TestServer(site.app.build_app())) as client:
        await _signed_in(client)
        response = await client.get(f"/api/web-chat/knowledge/pages?session_key={SESSION_KEY}")
        payload = await response.json()

    assert [page["page"] for page in payload["pages"]] == [f"page-{n:02d}" for n in range(20)]
    assert payload["total"] == 25
    assert [(body["offset"], body["limit"]) for _kind, body, _person in site.team.calls] == [(0, 20), (8, 12)]


@pytest.mark.asyncio
async def test_editors_are_named_and_person_ids_never_reach_the_browser(site) -> None:
    async def page_by(editor):
        site.team.reply = {"outcome": "ok", "page": _page(editor)}
        response = await client.get(f"/api/web-chat/knowledge/pages/team/deploys?session_key={SESSION_KEY}")
        return await response.text()

    async with TestClient(TestServer(site.app.build_app())) as client:
        await _signed_in(client)
        mine = await page_by({"kind": "person", "person": REFERENCES["user_alpha"]})
        named = await page_by({"kind": "person", "person": REFERENCES["user_beta"]})
        unnamed = await page_by({"kind": "person", "person": REFERENCES["user_gamma"]})
        stranger = await page_by({"kind": "person", "person": "p-unknown"})
        by_agent = await page_by({"kind": "agent", "agent_type": "KnowledgeCuratorAgent"})

    for text, label, person_id in (
        (mine, YOU_LABEL, "user_alpha"),
        (named, "Beatrix", "user_beta"),
        (unnamed, TEAM_MEMBER_LABEL, "user_gamma"),
        (stranger, TEAM_MEMBER_LABEL, "p-unknown"),
        (by_agent, "KnowledgeCuratorAgent", ""),
    ):
        assert json.loads(text)["page"]["last_editor"]["label"] == label
        assert not person_id or person_id not in text
        assert not person_id or REFERENCES.get(person_id, person_id) not in text


@pytest.mark.asyncio
async def test_text_longer_than_inline_limit_travels_as_blobs_in_web_chat(site) -> None:
    """Text over 32,768 characters (up to 500,000) is sent and received transparently via UA1_BLOBS."""

    exact = "x" * INLINE_TEXT_MAX_CHARS
    long_body = ("Long page text line.\n" * 3_000)[:60_000]
    long_note = ("Long note text.\n" * 2_500)[:40_000]
    page_blob_ref = await site.blobs.put(
        long_body.encode("utf-8"),
        media_type="text/plain",
        owner=BlobOwner(request_id="cmd-1", person_ref=REFERENCES["user_alpha"]),
    )
    reply_page = {**_page({"kind": "person", "person": REFERENCES["user_alpha"]}),
                  "content": {"type": "blob", "ref": page_blob_ref}}
    site.team.reply = {"outcome": "ok", "page": reply_page}

    async with TestClient(TestServer(site.app.build_app())) as client:
        headers = await _signed_in(client)
        save = "/api/web-chat/knowledge/pages/team/deploys/save"
        saved_exact = await client.post(save, headers=headers, json={"session_key": SESSION_KEY, "base_revision": 2,
                                                                     "body": exact})
        saved_long = await client.post(save, headers=headers, json={"session_key": SESSION_KEY, "base_revision": 2,
                                                                    "body": long_body})
        noted_long = await client.post("/api/web-chat/knowledge/pages/team/deploys/notes", headers=headers,
                                       json={"session_key": SESSION_KEY, "note": long_note})
        read_long = await client.get(f"/api/web-chat/knowledge/pages/team/deploys?session_key={SESSION_KEY}")
        read_payload = await read_long.json()

    assert saved_exact.status == 200 and saved_long.status == 200 and noted_long.status == 200
    assert read_long.status == 200 and read_payload["page"]["body"] == long_body
    [(kind_exact, body_exact, _), (kind_long, body_long, _), (kind_note, body_note, _), _read] = site.team.calls
    assert kind_exact == "knowledge.write" and body_exact["content"] == {"type": "inline", "text": exact}
    assert kind_long == "knowledge.write" and body_long["content"]["type"] == "blob"
    assert site.blobs.objects[body_long["content"]["ref"]["sha256"]].decode("utf-8") == long_body
    assert kind_note == "knowledge.add_note" and body_note["note"]["type"] == "blob"
    assert site.blobs.objects[body_note["note"]["ref"]["sha256"]].decode("utf-8") == long_note


def test_every_knowledge_action_becomes_a_contract_body() -> None:
    from assistant_gateway.application import knowledge_wire
    from custom_messages.contracts.control_v1 import KnowledgeCommandAction

    assert set(knowledge_wire._BODIES) == set(KnowledgeCommandAction)


@pytest.mark.asyncio
async def test_blob_transport_timeout_returns_503_and_refresh_guidance_after_save(site) -> None:
    import nats.errors
    from assistant_gateway.application.knowledge_pages import (
        BLOB_CHANGE_REPLY_READ_FAILED_TEXT,
        BLOB_WRITE_FAILED_TEXT,
    )

    long_body = "x" * (INLINE_TEXT_MAX_CHARS + 100)

    async def _timeout_put(*_args, **_kwargs):
        raise nats.errors.TimeoutError()

    site.blobs.put = _timeout_put  # type: ignore[method-assign]
    async with TestClient(TestServer(site.app.build_app())) as client:
        headers = await _signed_in(client)
        write_resp = await client.post(
            "/api/web-chat/knowledge/pages/team/deploys/save",
            headers=headers,
            json={"session_key": SESSION_KEY, "base_revision": 2, "body": long_body},
        )
        write_payload = await write_resp.json()

        # Post-save reply blob fetch timeout returns 503 telling the user the change was saved and to refresh.
        blob_ref = {"sha256": sha256_unpadded(b"saved"), "size": 5, "media_type": "text/plain"}
        site.team.reply = {
            "outcome": "ok",
            "page": {**_page({"kind": "person", "person": REFERENCES["user_alpha"]}), "content": {"type": "blob", "ref": blob_ref}},
        }

        async def _timeout_get(*_args, **_kwargs):
            raise nats.errors.TimeoutError()

        site.blobs.get = _timeout_get  # type: ignore[method-assign]
        note_resp = await client.post(
            "/api/web-chat/knowledge/pages/team/deploys/notes",
            headers=headers,
            json={"session_key": SESSION_KEY, "note": "Short note"},
        )
        note_payload = await note_resp.json()

    assert write_resp.status == 503
    assert write_payload["error"] == {"code": "runtime_error", "message": BLOB_WRITE_FAILED_TEXT}
    assert note_resp.status == 503
    assert note_payload["error"] == {"code": "runtime_error", "message": BLOB_CHANGE_REPLY_READ_FAILED_TEXT}


@pytest.mark.asyncio
async def test_f7_gateway_refuses_disabled_missing_title_and_over_limit_before_uploading_blobs(site) -> None:
    """F7 (SEC-4): GatewayKnowledgePages refuses disabled, missing-title, and over-limit requests before uploading blobs."""

    site.gateway.knowledge._max_body_chars = 40_000
    site.gateway.knowledge._max_note_chars = 35_000
    long_over_body = "b" * 40_001
    long_over_note = "n" * 35_001
    long_valid_body = "v" * 36_000

    async with TestClient(TestServer(site.app.build_app())) as client:
        headers = await _signed_in(client)

        # 1. Missing title on new page with long body -> refused before uploading any blob.
        no_title = await client.post(
            "/api/web-chat/knowledge/pages/team",
            headers=headers,
            json={"session_key": SESSION_KEY, "title": "   ", "body": long_valid_body},
        )
        assert no_title.status == 400
        assert (await no_title.json())["error"]["code"] == "invalid_request"

        # 2. Body exceeding configured max_body_chars -> refused before uploading any blob.
        over_body = await client.post(
            "/api/web-chat/knowledge/pages/team/deploys/save",
            headers=headers,
            json={"session_key": SESSION_KEY, "base_revision": 2, "body": long_over_body},
        )
        assert over_body.status == 400
        assert (await over_body.json())["error"]["code"] == "invalid_request"

        # 3. Note exceeding configured max_note_chars -> refused before uploading any blob.
        over_note = await client.post(
            "/api/web-chat/knowledge/pages/team/deploys/notes",
            headers=headers,
            json={"session_key": SESSION_KEY, "note": long_over_note},
        )
        assert over_note.status == 400
        assert (await over_note.json())["error"]["code"] == "invalid_request"

        # 4. Knowledge disabled -> refused with knowledge_off (503) before uploading any blob.
        site.gateway.knowledge._enabled = False
        disabled_resp = await client.post(
            "/api/web-chat/knowledge/pages/team/deploys/save",
            headers=headers,
            json={"session_key": SESSION_KEY, "base_revision": 2, "body": long_valid_body},
        )
        assert disabled_resp.status == 503
        assert (await disabled_resp.json())["error"]["code"] == "knowledge_off"

    assert site.blobs.objects == {}
    assert site.team.calls == []


@pytest.mark.asyncio
async def test_gateway_refuses_invalid_page_design_before_uploading_blobs(site) -> None:
    """A2: Gateway HTTP write/edit/publish-edited routes refuse invalid design: with 400 plain message before blob upload."""

    bad_design = "---\ndesign:\n  style: neon-cyber\n---\n\n# Heading\n"
    broken_yaml_design = "---\ndesign:\n  style: studio\ntitle: \"unterminated\n---\nBody.\n"

    async with TestClient(TestServer(site.app.build_app())) as client:
        headers = await _signed_in(client)

        create_resp = await client.post(
            "/api/web-chat/knowledge/pages/team",
            headers=headers,
            json={"session_key": SESSION_KEY, "title": "Bad", "body": bad_design},
        )
        assert create_resp.status == 400
        create_payload = await create_resp.json()
        assert create_payload["error"]["code"] == "invalid_request"
        assert "Unknown page design style" in create_payload["error"]["message"]

        edit_resp = await client.post(
            "/api/web-chat/knowledge/pages/team/deploys/save",
            headers=headers,
            json={"session_key": SESSION_KEY, "base_revision": 2, "body": broken_yaml_design},
        )
        assert edit_resp.status == 400
        edit_payload = await edit_resp.json()
        assert edit_payload["error"]["code"] == "invalid_request"
        assert "Invalid YAML syntax" in edit_payload["error"]["message"]

        publish_resp = await client.post(
            "/api/web-chat/knowledge/contributions/kb_c_1/publish",
            headers=headers,
            json={
                "session_key": SESSION_KEY,
                "edited": True,
                "title": "Deploys",
                "body": "---\ndesign: studio\n---\nBody.",
            },
        )
        assert publish_resp.status == 400
        publish_payload = await publish_resp.json()
        assert publish_payload["error"]["code"] == "invalid_request"
        assert "must be a mapping" in publish_payload["error"]["message"]

    assert site.blobs.objects == {}
    assert site.team.calls == []


@pytest.mark.asyncio
async def test_gateway_page_and_contribution_reads_provide_stripped_display_body(site) -> None:
    """A9 + C27: Gateway returns Python strip_front_matter(body) as display_body while keeping raw body intact."""
    from pathlib import Path

    fixtures = json.loads(
        (Path(__file__).resolve().parents[1] / "visual_language" / "fixtures" / "front_matter.json").read_text(
            encoding="utf-8"
        )
    )

    async with TestClient(TestServer(site.app.build_app())) as client:
        await _signed_in(client)
        for case in fixtures["parse_cases"]:
            if "expected_stripped_body" not in case:
                continue
            page = _page({"kind": "person", "person": REFERENCES["user_alpha"]})
            page["content"] = {"type": "inline", "text": case["source"]}
            site.team.reply = {"outcome": "ok", "page": page}
            response = await client.get(f"/api/web-chat/knowledge/pages/team/deploys?session_key={SESSION_KEY}")
            assert response.status == 200, case["id"]
            payload = await response.json()
            assert payload["page"]["body"] == case["source"], case["id"]
            assert payload["page"]["display_body"] == case["expected_stripped_body"], case["id"]

        # Contribution preview also carries display_body for proposed new pages with column-0 list + emoji.
        proposal_body = "---\ntitle: 🚀 Launch plan\ntags:\n- a\n- b\ndesign:\n  style: atlas\n---\n\nLaunch body.\n"
        site.team.reply = {
            "outcome": "ok",
            "contribution": {
                "contribution_id": "kc_1",
                "kind": "create",
                "page": "launch-plan",
                "title": "Launch plan",
                "page_type": "reference",
                "summary": "",
                "tags": [],
                "content": {"type": "inline", "text": proposal_body},
                "change_summary": "Add launch plan",
                "base_revision": 0,
                "author": {"kind": "agent", "agent_type": "TeamLead"},
                "created_at": "2026-10-10T12:00:00.000Z",
                "review_flags": [],
            },
        }
        contrib_resp = await client.get(f"/api/web-chat/knowledge/contributions/kc_1?session_key={SESSION_KEY}")
        assert contrib_resp.status == 200
        contrib_payload = await contrib_resp.json()
        assert contrib_payload["contribution"]["body"] == proposal_body
        assert contrib_payload["contribution"]["display_body"] == "Launch body.\n"
