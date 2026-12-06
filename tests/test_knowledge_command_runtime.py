"""The manager's side of the Web Chat Knowledge page (``ManagerKnowledgeCommand``).

The person comes only from the gateway-signed context; ``personal`` is always
that person's own space; a person's team edit publishes directly; the
never-stored rules and review confirmation apply; a person publishes or
withdraws only their own proposals.
"""

from __future__ import annotations

import logging
from pathlib import Path

import pytest

from custom_agents.knowledge_command_runtime import handle_manager_knowledge_command
from custom_messages.contracts.control_v1 import (
    KnowledgeCommandAction,
    KnowledgeCommandPayload,
    ManagerKnowledgeCommand,
)
from custom_messages.contracts.routing_v1 import GatewayContext, MessageHeader, MessageMeta
from knowledge_base.service import DraftInput
from knowledge_base.vocabulary import ContributionStatus
from storage.knowledge_repository import create_knowledge_repository
from tests.knowledge_support import agent as agent_actor
from tests.test_manager_control_runtime import (  # noqa: F401
    _bootstrap_agent,
    _CaptureComms,
    _config,
    _gateway_signing_keys,
    _signed,
)

SECRET = "hunter2-Correct-Horse-9"


@pytest.fixture
def manager(tmp_path: Path):
    config = _config(tmp_path)
    agent = _bootstrap_agent(config)
    agent.team_comms = _CaptureComms()
    agent._logger = logging.getLogger("test.knowledge_command")
    agent.knowledge_config = {}
    agent._knowledge_repository = create_knowledge_repository(config.manager_storage_settings)
    return agent


def _context(agent, person: str, *, claimed: str = "", roles: tuple[str, ...] = ("member",)) -> GatewayContext:
    signed = _signed(GatewayContext(canonical_user_id=person), team_id=agent.team_id, roles=list(roles))
    return signed.model_copy(update={"canonical_user_id": claimed}) if claimed else signed


async def _send(agent, context: GatewayContext, **fields) -> ManagerKnowledgeCommand:
    await handle_manager_knowledge_command(
        agent,
        command=ManagerKnowledgeCommand(command=KnowledgeCommandPayload(**fields)),
        msg_header=MessageHeader(from_agent_id="gateway", response_routing_key="gateway"),
        msg_meta=MessageMeta(gateway_context=context),
    )
    return agent.team_comms.messages[-1].msg_content


def _write(agent, person: str, space: str = "team", **fields):
    return _send(agent, _context(agent, person), action=KnowledgeCommandAction.WRITE, space=space, **fields)


@pytest.mark.asyncio
async def test_an_unsigned_command_changes_nothing(manager) -> None:
    response = await _send(
        manager, GatewayContext(canonical_user_id="alice"),
        action=KnowledgeCommandAction.WRITE, title="Deploys", body="Deploy after smoke tests.",
    )

    assert response.success is False and response.error_code == "authorization_denied"
    assert response.error_message.startswith("unsigned_sender")
    listed = await _send(manager, _context(manager, "alice"), action=KnowledgeCommandAction.LIST)
    assert listed.result.total == 0


@pytest.mark.asyncio
async def test_personal_pages_belong_to_the_signed_person_whatever_the_message_claims(manager) -> None:
    # Signed for alice; the unsigned copy claims bob.
    saved = await _send(
        manager, _context(manager, "alice", claimed="bob"),
        action=KnowledgeCommandAction.WRITE, space="personal", title="Travel", body="Window seats.",
    )
    assert saved.success is True and saved.result.page.space == "personal"

    alice = await _send(manager, _context(manager, "alice"), action=KnowledgeCommandAction.READ, space="personal", page="travel")
    bob = await _send(manager, _context(manager, "bob"), action=KnowledgeCommandAction.READ, space="personal", page="travel")
    bob_list = await _send(manager, _context(manager, "bob"), action=KnowledgeCommandAction.LIST, space="personal")

    assert alice.result.page.body == "Window seats."
    assert (bob.success, bob.error_code) == (False, "not_found")
    assert bob_list.result.total == 0 and bob_list.result.pages == []


@pytest.mark.asyncio
async def test_a_persons_team_edit_publishes_directly_with_the_person_as_editor(manager) -> None:
    created = await _write(manager, "alice", title="Release process", body="Tag, then publish.")
    edited = await _write(
        manager, "bob", page="release-process", base_revision=created.result.page.revision,
        title="Release process", body="Tag, test, then publish.",
    )
    history = await _send(manager, _context(manager, "alice"), action=KnowledgeCommandAction.HISTORY, page="release-process")

    assert edited.success is True and edited.result.page.revision == 2
    assert edited.result.page.body == "Tag, test, then publish."
    assert edited.result.page.last_editor.kind == "person" and edited.result.page.last_editor.person_id == "bob"
    assert [revision.editor.person_id for revision in history.result.revisions] == ["bob", "alice"]
    pending = manager._knowledge_repository.list_contributions(
        team_id=manager.team_id, owner_person_id="bob", status=ContributionStatus.PENDING, limit=10
    )
    assert pending == []


@pytest.mark.asyncio
async def test_never_stored_content_is_refused_by_field_and_place_without_its_value(manager) -> None:
    refused = await _write(manager, "alice", title="Database", body=f"Host db1.\npassword: {SECRET}")

    assert (refused.success, refused.error_code) == (False, "sensitive_content")
    assert [(flag.field, flag.line) for flag in refused.review_flags] == [("body", 2)]
    serialized = refused.model_dump_json()
    assert SECRET not in serialized
    assert refused.command.body == ""


@pytest.mark.asyncio
async def test_a_person_publishes_and_withdraws_only_their_own_proposals(manager, tmp_path) -> None:
    await _write(manager, "alice", title="Deploys", body="Deploy on Tuesdays.")
    service = _service(manager)
    # An agent working for alice: its team edits wait for her as proposals.
    worker = agent_actor("worker_1", person="alice")
    edit = service.write(
        _with_team(worker, manager), "team/deploys", DraftInput(title="Deploys", body="Deploy on Tuesdays and Fridays."),
        base_revision=1,
    ).contribution
    note = service.add_note(_with_team(worker, manager), "team/deploys", "Fridays need two reviewers.").contribution

    listed = await _send(manager, _context(manager, "alice"), action=KnowledgeCommandAction.LIST_CONTRIBUTIONS)
    shown = await _send(
        manager, _context(manager, "alice"), action=KnowledgeCommandAction.READ_CONTRIBUTION, contribution_id=edit.contribution_id
    )
    bob_read = await _send(
        manager, _context(manager, "bob"), action=KnowledgeCommandAction.READ_CONTRIBUTION, contribution_id=edit.contribution_id
    )
    bob_withdraw = await _send(
        manager, _context(manager, "bob"), action=KnowledgeCommandAction.WITHDRAW_CONTRIBUTION, contribution_id=edit.contribution_id
    )
    published = await _send(
        manager, _context(manager, "alice"), action=KnowledgeCommandAction.PUBLISH_CONTRIBUTION,
        contribution_id=edit.contribution_id, edited=True, title="Deploys", body="Deploy on Tuesdays and Fridays (with review).",
        base_revision=shown.result.contribution.current.revision,
    )
    withdrawn = await _send(
        manager, _context(manager, "alice"), action=KnowledgeCommandAction.WITHDRAW_CONTRIBUTION, contribution_id=note.contribution_id
    )

    assert listed.result.total == 2 and all(item.body == "" for item in listed.result.contributions)
    assert shown.result.contribution.current.body == "Deploy on Tuesdays."
    assert shown.result.contribution.body == "Deploy on Tuesdays and Fridays."
    assert (bob_read.error_code, bob_withdraw.error_code) == ("not_found", "not_found")
    assert published.success is True
    assert published.result.page.body == "Deploy on Tuesdays and Fridays (with review)."
    assert withdrawn.success is True
    remaining = await _send(manager, _context(manager, "alice"), action=KnowledgeCommandAction.LIST_CONTRIBUTIONS)
    assert remaining.result.total == 0


def _service(agent):
    from custom_tools.providers.knowledge import knowledge_service

    return knowledge_service(agent)


def _with_team(actor, agent):
    from dataclasses import replace

    return replace(actor, team_id=agent.team_id)


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["note", "create"])
async def test_edited_proposals_publish_only_the_persons_redacted_text(manager, kind) -> None:
    service = _service(manager)
    worker = _with_team(agent_actor("worker_1", person="alice"), manager)
    if kind == "note":
        await _write(manager, "alice", title="Runbook", body="Check the workers.")
        proposed = service.add_note(worker, "team/runbook", "Email alice@example.com.")
    else:
        proposed = service.write(
            worker, "team/runbook", DraftInput(title="Runbook", body="Check the workers.", summary="Email alice@example.com.")
        )
    bob = await _send(
        manager, _context(manager, "bob"), action=KnowledgeCommandAction.PUBLISH_CONTRIBUTION,
        contribution_id=proposed.contribution.contribution_id, edited=True, body="Contact the on-call lead.", summary="",
    )
    assert (bob.success, bob.error_code) == (False, "not_found")
    published = await _send(
        manager, _context(manager, "alice"), action=KnowledgeCommandAction.PUBLISH_CONTRIBUTION,
        contribution_id=proposed.contribution.contribution_id, edited=True, title="Runbook",
        body="Contact the on-call lead.", summary="", base_revision=1 if kind == "note" else 0,
    )
    assert published.success is True
    viewed = await _send(manager, _context(manager, "bob"), action=KnowledgeCommandAction.READ, page="runbook")
    assert "alice@example.com" not in viewed.result.model_dump_json()
    if kind == "note":
        assert [note.body for note in viewed.result.page.open_notes] == ["Contact the on-call lead."]
    else:
        assert viewed.result.page.body == "Contact the on-call lead." and viewed.result.page.summary == ""
