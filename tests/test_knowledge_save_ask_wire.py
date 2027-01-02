"""Checkpoint 2 tests for Protocol 1.5 knowledge.save_ask_conversation, list metadata, team_services, and gateway wire."""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pytest

from access_control.knowledge_access import knowledge_command_access, knowledge_target
from access_control.ownership import PRIVATE_CREATE, RESOURCE_KNOWLEDGE_PERSONAL_PAGE
from access_control.people_directory import PeopleDirectory
from assistant_gateway.application.knowledge_pages import GatewayKnowledgePages, GatewayKnowledgeRefused
from assistant_gateway.application.knowledge_wire import KnowledgeRequestNotSent, knowledge_request
from assistant_gateway.application.route_context import GatewayRouteContextV1
from assistant_gateway.application.team_commands import GatewayTeamCommandService
from assistant_gateway.team_services_client import AccessStorePersonReferences
from custom_messages.contracts.access_v2 import PersonStanding, TeamPersonV1
from custom_messages.contracts.control_v1 import (
    KnowledgeCommandAction,
    KnowledgeCommandPayload,
)
from custom_messages.wire import kinds
from custom_messages.wire.frame import FrameRefused
from custom_messages.wire.sizes import INLINE_TEXT_MAX_CHARS
from custom_transport.protocol1.knowledge_blobs import ClientBlobStore
from runtime_settings.knowledge import knowledge_settings
from storage.access_repository import AccessRepository
from storage.blob_index_repository import BlobIndexRepository
from storage.config import resolve_storage_settings
from storage.knowledge_repository import create_knowledge_repository
from team_services.blobs import BlobOperations, BlobService
from team_services.knowledge import KNOWLEDGE_KINDS, KnowledgeOperations
from tests import message_contract_support as fixtures
from tests.team_services_support import checked_reply, stand_in_frame
from tests.test_protocol1_blobs import FakeJetStream
from visual_language.ask_conversation import (
    ASK_CONVERSATION_PART_TAG,
    ASK_CONVERSATION_TAG,
    AskConversationLastPage,
    AskConversationMeta,
    render_ask_conversation_front_matter,
)

TEAM = "team_example"
ALICE_REF = "p-AliceRef00000000000001"


def _ask_body(
    *,
    thread_id: str = "a1b2c3d4e5f6",
    text: str = "## You · 2026-12-17 21:00 UTC\n\nSee [[team/deployment-guide]].\n",
    message_count: int = 2,
    part: int | None = None,
    part_count: int | None = None,
    previous_part: str = "",
    next_part: str = "",
    last_page_title: str = "Deployment guide",
) -> str:
    meta = AskConversationMeta(
        thread_id=thread_id,
        started_at="2026-12-17T21:00:00Z",
        ended_at="2026-12-17T21:05:00Z",
        message_count=message_count,
        thread_name="Ask · Knowledge · Deployment guide",
        last_page=AskConversationLastPage(
            link="[[team/deployment-guide]]",
            revision=1,
            title=last_page_title,
        ),
        pages=("[[team/deployment-guide]]",),
        part=part,
        part_count=part_count,
        previous_part=previous_part,
        next_part=next_part,
    )
    return render_ask_conversation_front_matter(meta) + text


class _InProcessPort:
    def __init__(self, knowledge_ops: KnowledgeOperations, blob_ops: BlobOperations) -> None:
        self._knowledge_ops = knowledge_ops
        self._blob_ops = blob_ops
        self.calls: list[tuple[str, dict[str, Any]]] = []

    async def command(self, kind: str, body: dict[str, Any], *, person_ref: str, request_id: str) -> dict[str, Any]:
        self.calls.append((kind, body))
        frame = stand_in_frame(TEAM, kind, body, person_ref=person_ref, request_id=request_id)
        if kind == "blobs.register":
            return checked_reply(kind, await self._blob_ops.handlers()[kind](frame))
        return checked_reply(kind, await self._knowledge_ops.handle(frame))


def _make_stack(tmp_path: Path):
    storage = resolve_storage_settings({"backend": "sqlite", "sqlite": {"path": str(tmp_path / "team.db")}})
    access = AccessRepository(storage)
    now = datetime(2026, 12, 17, 21, 10, 0, tzinfo=timezone.utc)
    access.record_person(
        TeamPersonV1(
            team_id=TEAM,
            person_id="alice",
            person_ref=ALICE_REF,
            standing=PersonStanding.ACTIVE,
            roles=("member",),
            changed_at_utc=now,
        )
    )
    people = PeopleDirectory(access, TEAM)
    js = FakeJetStream()
    blob_service = BlobService(
        repository=BlobIndexRepository(storage),
        people=people,
        js=js,
        team_id=TEAM,
        clock=lambda: now,
    )
    blob_ops = BlobOperations(blob_service, people, logging.getLogger("test.blobs"))
    repo = create_knowledge_repository(storage)
    settings = knowledge_settings(
        {
            "enabled": True,
            "limits": {"max_body_chars": 100_000},
            "sensitive_content": {
                "blocked_patterns": [{"name": "test-secret", "pattern": r"TOPSECRET_[0-9]{4}"}],
            },
        }
    )
    ops = KnowledgeOperations(
        repo,
        people,
        settings,
        clock=lambda: now,
        logger=logging.getLogger("test.ts_knowledge"),
        blobs=blob_service,
    )
    port = _InProcessPort(ops, blob_ops)
    references = AccessStorePersonReferences(storage, TEAM)
    cmd_counter = {"n": 0}

    def _cmd_id() -> str:
        cmd_counter["n"] += 1
        return f"cmd_ask_{cmd_counter['n']}"

    team_commands = GatewayTeamCommandService(
        team_services=port,
        references=references,
        request_ids=_cmd_id,
    )
    counter = {"n": 0}

    def _req_id() -> str:
        counter["n"] += 1
        return f"blob_reg_{counter['n']}"

    async def _register(reg_body: dict[str, Any]) -> dict[str, Any]:
        return await port.command(
            "blobs.register",
            reg_body,
            person_ref=ALICE_REF,
            request_id=str(reg_body["request_id"]),
        )

    client_blobs = ClientBlobStore(
        get_js=lambda: _async_val(js),
        team=TEAM,
        register=_register,
        request_ids=_req_id,
    )
    pages = GatewayKnowledgePages(
        team_commands=team_commands,
        references=references,
        display_name=lambda pid: "Alice" if pid == "alice" else pid,
        enabled=True,
        blobs=client_blobs,
        max_body_chars=100_000,
        team_id=TEAM,
    )
    ctx = GatewayRouteContextV1(
        session_key="sess_ask_1",
        channel_name="website",
        user_id="alice",
        chat_id="web-chat",
        canonical_user_id="alice",
    )
    return ops, pages, ctx, port


async def _async_val(val: Any) -> Any:
    return val


def test_protocol_15_save_ask_conversation_contract_and_sender_rules() -> None:
    assert kinds.PROTOCOL == "1.10"
    spec = kinds.KINDS["knowledge.save_ask_conversation"]
    assert spec.senders == ("gateway",)
    assert spec.receivers == ("team_services",)
    assert spec.authority == "required"
    assert "knowledge.save_ask_conversation" in KNOWLEDGE_KINDS

    # Valid request/reply examples verify cleanly against Protocol 1.5 wire verifier.
    for name in ("full", "blob-content"):
        frame = fixtures.example_frame("knowledge.save_ask_conversation", name)
        verified = fixtures.verify(json.dumps(frame).encode(), frame)
        assert verified.body is not None
        assert verified.body.page == "ask-20261022-0420-rollback-a1b2c3"

    list_reply = fixtures.example_frame("knowledge.list.reply", "ask-conversation-history")
    verified_list = fixtures.verify(json.dumps(list_reply).encode(), list_reply)
    assert verified_list.body is not None
    assert verified_list.body.pages[0].ask_conversation.message_count == 2

    # Non-gateway hosts (lead_host / worker_host) cannot send knowledge.save_ask_conversation (C24).
    lead_example = fixtures.example_frame("knowledge.write", "agent-team-proposal")
    forged_with_gateway_token = fixtures.example_frame("knowledge.save_ask_conversation", "full")
    forged_with_gateway_token["issuer"] = dict(lead_example["issuer"])
    forged_with_gateway_token["subject"] = lead_example["subject"]
    with pytest.raises(FrameRefused) as refused_gateway_tok:
        fixtures.verify(fixtures.resign(forged_with_gateway_token), forged_with_gateway_token)
    assert refused_gateway_tok.value.code == "wrong_sender"

    forged_with_lead_token = dict(forged_with_gateway_token, authority=dict(lead_example["authority"]))
    with pytest.raises(FrameRefused) as refused_lead_tok:
        fixtures.verify(fixtures.resign(forged_with_lead_token), forged_with_lead_token)
    assert refused_lead_tok.value.code == "wrong_sender"


def test_knowledge_access_and_wire_validation_for_save_ask_conversation() -> None:
    # Even if space="team" is set on payload, ownership target is always personal space for person_id.
    payload = KnowledgeCommandPayload(
        action=KnowledgeCommandAction.SAVE_ASK_CONVERSATION,
        space="team",
        page="ask-20261217-2100-abc123",
        title="How do we roll back?",
        tags=[ASK_CONVERSATION_TAG],
        body=_ask_body(),
    )
    target = knowledge_target(payload, person_id="alice")
    assert target.resource_type == RESOURCE_KNOWLEDGE_PERSONAL_PAGE
    assert target.resource_id == "personal/ask-20261217-2100-abc123"
    assert target.action == PRIVATE_CREATE
    assert target.owner_person_id == "alice"
    assert knowledge_command_access(payload, person_id="alice", team_id=TEAM, roles=("member",)).allowed is True

    kind, wire_body = knowledge_request(payload)
    assert kind == "knowledge.save_ask_conversation"
    assert "space" not in wire_body
    assert wire_body["page"] == "ask-20261217-2100-abc123"
    assert wire_body["tags"] == [ASK_CONVERSATION_TAG]

    # Missing required fields are refused before sending.
    for bad in (
        KnowledgeCommandPayload(action=KnowledgeCommandAction.SAVE_ASK_CONVERSATION, title="T", body="B", tags=[ASK_CONVERSATION_TAG]),
        KnowledgeCommandPayload(action=KnowledgeCommandAction.SAVE_ASK_CONVERSATION, page="ask-1", body="B", tags=[ASK_CONVERSATION_TAG]),
        KnowledgeCommandPayload(action=KnowledgeCommandAction.SAVE_ASK_CONVERSATION, page="ask-1", title="T", tags=[ASK_CONVERSATION_TAG]),
        KnowledgeCommandPayload(action=KnowledgeCommandAction.SAVE_ASK_CONVERSATION, page="ask-1", title="T", body="B"),
    ):
        with pytest.raises(KnowledgeRequestNotSent):
            knowledge_request(bad)

    # LIST forwards tag and limit up to 50 (History uses limit=25).
    list_kind, list_body = knowledge_request(
        KnowledgeCommandPayload(
            action=KnowledgeCommandAction.LIST,
            space="personal",
            tag=ASK_CONVERSATION_TAG,
            limit=25,
        )
    )
    assert list_kind == "knowledge.list"
    assert list_body["tag"] == ASK_CONVERSATION_TAG
    assert list_body["limit"] == 25


@pytest.mark.asyncio
async def test_team_services_unchanged_retry_stores_receipt_and_succeeds(tmp_path: Path) -> None:
    """C16: retrying unchanged parts under new retry keys through KnowledgeOperations returns ok, not AnswerUnknown."""
    ops, _pages, _ctx, _port = _make_stack(tmp_path)
    base = "ask-20261217-2100-retry02"
    part2_body = {
        "request_id": "req_p2_first",
        "page": f"{base}-part-2",
        "title": "Rollback walkthrough (Part 2)",
        "tags": [ASK_CONVERSATION_PART_TAG],
        "content": {
            "type": "inline",
            "text": _ask_body(
                thread_id="retry02a",
                part=2,
                part_count=2,
                previous_part=f"[[personal/{base}]]",
                text="## Team lead · 2026-12-17 21:02 UTC\n\nPart 2 text.\n",
            ),
        },
    }
    part1_body = {
        "request_id": "req_p1_first",
        "page": base,
        "title": "Rollback walkthrough",
        "tags": [ASK_CONVERSATION_TAG],
        "content": {
            "type": "inline",
            "text": _ask_body(
                thread_id="retry02a",
                part=1,
                part_count=2,
                next_part=f"[[personal/{base}-part-2]]",
                text="## You · 2026-12-17 21:00 UTC\n\nPart 1 text.\n",
            ),
        },
    }

    r2_first = checked_reply(
        "knowledge.save_ask_conversation",
        await ops.handle(
            stand_in_frame(TEAM, "knowledge.save_ask_conversation", part2_body, person_ref=ALICE_REF, request_id="req_p2_first")
        ),
    )
    assert r2_first["outcome"] == "ok"
    assert r2_first["page"]["seen_version"] == "1"

    # Simulate partial-failure retry: gateway resends Part 2 unchanged with a new request_id before Part 1.
    part2_retry = {**part2_body, "request_id": "req_p2_retry"}
    r2_retry = checked_reply(
        "knowledge.save_ask_conversation",
        await ops.handle(
            stand_in_frame(TEAM, "knowledge.save_ask_conversation", part2_retry, person_ref=ALICE_REF, request_id="req_p2_retry")
        ),
    )
    assert r2_retry["outcome"] == "ok"
    assert r2_retry["page"]["seen_version"] == "1"

    # Replaying the exact same retry frame also returns the stored receipt cleanly.
    r2_replay = checked_reply(
        "knowledge.save_ask_conversation",
        await ops.handle(
            stand_in_frame(TEAM, "knowledge.save_ask_conversation", part2_retry, person_ref=ALICE_REF, request_id="req_p2_retry")
        ),
    )
    assert r2_replay["outcome"] == "ok"
    assert r2_replay["page"]["seen_version"] == "1"

    # Now Part 1 saves and completes the conversation.
    r1_first = checked_reply(
        "knowledge.save_ask_conversation",
        await ops.handle(
            stand_in_frame(TEAM, "knowledge.save_ask_conversation", part1_body, person_ref=ALICE_REF, request_id="req_p1_first")
        ),
    )
    assert r1_first["outcome"] == "ok"
    assert r1_first["page"]["seen_version"] == "1"


@pytest.mark.asyncio
async def test_gateway_save_list_history_blob_backlinks_and_refusals(tmp_path: Path) -> None:
    _ops, pages, ctx, port = _make_stack(tmp_path)

    # Seed a team page that the saved Ask conversation links to, so we also check backlinks schema validity.
    await pages.run(
        ctx,
        KnowledgeCommandPayload(
            action=KnowledgeCommandAction.WRITE,
            space="team",
            page="deployment-guide",
            title="Deployment guide",
            body="Deploy carefully.",
        ),
    )

    base = "ask-20261217-2100-hist01"
    # Save a 2-part conversation via GatewayKnowledgePages (Part 2 first, then Part 1).
    await pages.run(
        ctx,
        KnowledgeCommandPayload(
            action=KnowledgeCommandAction.SAVE_ASK_CONVERSATION,
            space="personal",
            page=f"{base}-part-2",
            title="How do we roll back? (Part 2)",
            tags=[ASK_CONVERSATION_PART_TAG],
            body=_ask_body(
                thread_id="hist01a",
                part=2,
                part_count=2,
                previous_part=f"[[personal/{base}]]",
                text="## Team lead · 2026-12-17 21:02 UTC\n\nFollow [[team/deployment-guide]].\n",
            ),
        ),
    )
    saved_p1 = await pages.run(
        ctx,
        KnowledgeCommandPayload(
            action=KnowledgeCommandAction.SAVE_ASK_CONVERSATION,
            space="personal",
            page=base,
            title="How do we roll back?",
            tags=[ASK_CONVERSATION_TAG],
            body=_ask_body(
                thread_id="hist01a",
                part=1,
                part_count=2,
                next_part=f"[[personal/{base}-part-2]]",
                text="## You · 2026-12-17 21:00 UTC\n\nHow do we roll back?\n",
            ),
        ),
    )
    assert saved_p1.page is not None
    assert saved_p1.page.space == "personal"
    assert saved_p1.page.page == base

    # History list filters by tag=ask-conversation and returns ONLY Part 1 with parsed ask_conversation summary.
    history = await pages.run(
        ctx,
        KnowledgeCommandPayload(
            action=KnowledgeCommandAction.LIST,
            space="personal",
            tag=ASK_CONVERSATION_TAG,
            limit=25,
        ),
    )
    assert history.total == 1
    assert len(history.pages) == 1
    item = history.pages[0]
    assert item.page == base
    assert item.ask_conversation is not None
    assert item.ask_conversation.started_at == "2026-12-17T21:00:00.000Z"
    assert item.ask_conversation.ended_at == "2026-12-17T21:05:00.000Z"
    assert item.ask_conversation.message_count == 2
    assert item.ask_conversation.part == 1
    assert item.ask_conversation.part_count == 2
    assert item.ask_conversation.last_page_title == "Deployment guide"

    # Reading team/deployment-guide (which now has a backlink from the saved Ask page) stays schema-valid.
    read_team = await pages.run(
        ctx,
        KnowledgeCommandPayload(action=KnowledgeCommandAction.READ, space="team", page="deployment-guide"),
    )
    assert read_team.page is not None
    assert any(bl.page == base for bl in read_team.page.backlinks)

    # Ordinary write to the saved Ask conversation page is refused as authorization_denied (wire not_allowed).
    with pytest.raises(GatewayKnowledgeRefused) as edit_err:
        await pages.run(
            ctx,
            KnowledgeCommandPayload(
                action=KnowledgeCommandAction.WRITE,
                space="personal",
                page=base,
                base_revision=1,
                body="Tampered body.",
            ),
        )
    assert edit_err.value.code == "authorization_denied"

    # Sensitive content refusal returns sensitive_content with body line review_flags (C06).
    with pytest.raises(GatewayKnowledgeRefused) as sens_err:
        await pages.run(
            ctx,
            KnowledgeCommandPayload(
                action=KnowledgeCommandAction.SAVE_ASK_CONVERSATION,
                space="personal",
                page="ask-20261217-2100-sens01",
                title="Secret test",
                tags=[ASK_CONVERSATION_TAG],
                body=_ask_body(
                    thread_id="sens01a",
                    text="## You · 2026-12-17 21:00 UTC\n\nCode is TOPSECRET_1234.\n",
                ),
            ),
        )
    assert sens_err.value.code == "sensitive_content"
    assert sens_err.value.review_flags
    assert sens_err.value.review_flags[0].field == "body"
    assert sens_err.value.review_flags[0].line > 0

    # Large saved conversation (> INLINE_TEXT_MAX_CHARS) spills cleanly to UA1_BLOBS and round-trips.
    big_text = "## You · 2026-12-17 21:00 UTC\n\n" + ("Long answer detail. " * 2000) + "\n"
    assert len(big_text) > INLINE_TEXT_MAX_CHARS
    big_slug = "ask-20261217-2100-blob01"
    port.calls.clear()
    saved_big = await pages.run(
        ctx,
        KnowledgeCommandPayload(
            action=KnowledgeCommandAction.SAVE_ASK_CONVERSATION,
            space="personal",
            page=big_slug,
            title="Large conversation",
            tags=[ASK_CONVERSATION_TAG],
            body=_ask_body(thread_id="blob01a", text=big_text),
        ),
    )
    assert saved_big.page is not None
    assert saved_big.page.page == big_slug
    assert "Long answer detail." in saved_big.page.body
    save_wire_call = next(body for kind, body in port.calls if kind == "knowledge.save_ask_conversation")
    assert save_wire_call["content"]["type"] == "blob"


@pytest.mark.asyncio
async def test_knowledge_list_survives_corrupt_stored_ask_conversation_block(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """C23: one stored page with an invalid ask_conversation block logs a warning and still lists."""
    import sqlite3

    _ops, pages, ctx, _port = _make_stack(tmp_path)

    # Create a normal personal page alongside a saved Ask conversation page.
    await pages.run(
        ctx,
        KnowledgeCommandPayload(
            action=KnowledgeCommandAction.WRITE,
            space="personal",
            page="ordinary-note",
            title="Ordinary personal note",
            body="Just a regular note.",
        ),
    )
    saved = await pages.run(
        ctx,
        KnowledgeCommandPayload(
            action=KnowledgeCommandAction.SAVE_ASK_CONVERSATION,
            space="personal",
            page="ask-20261217-2100-badrow",
            title="Bad block test",
            tags=[ASK_CONVERSATION_TAG],
            body=_ask_body(thread_id="badrow1"),
        ),
    )
    assert saved.page is not None

    # Simulate imported/corrupted stored front matter with a lowercase 'z' timestamp directly in SQLite.
    bad_body = saved.page.body.replace('"2026-12-17T21:00:00Z"', '"2026-12-17T21:00:00z"')
    assert bad_body != saved.page.body
    with sqlite3.connect(tmp_path / "team.db") as conn:
        conn.execute(
            "UPDATE knowledge_pages SET body = ? WHERE slug = ?",
            (bad_body, "ask-20261217-2100-badrow"),
        )
        conn.commit()

    caplog.clear()
    with caplog.at_level(logging.WARNING):
        listed = await pages.run(
            ctx,
            KnowledgeCommandPayload(
                action=KnowledgeCommandAction.LIST,
                space="personal",
                limit=25,
            ),
        )
    by_slug = {item.page: item for item in listed.pages}
    assert "ordinary-note" in by_slug
    assert "ask-20261217-2100-badrow" in by_slug
    assert by_slug["ask-20261217-2100-badrow"].ask_conversation is None
    assert any(
        "knowledge_list_invalid_ask_summary" in rec.message and "ask-20261217-2100-badrow" in rec.message
        for rec in caplog.records
    )
