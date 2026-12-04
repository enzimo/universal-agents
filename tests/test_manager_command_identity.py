"""Verified gateway-signed command identity checks (``verified_command_person``).

Memory, knowledge, topic, schedule, task, objective, and person-standing
commands moved to ``team_services`` (``svc.team``) where ``command_person``
verifies the protocol 1 authority token. ``verified_command_person`` remains
for retired gateway commands and agent-side context checks.
"""

from __future__ import annotations

import logging
from pathlib import Path

import pytest

from custom_agents.manager_control_runtime import verified_command_person
from custom_messages.contracts.routing_v1 import GatewayContext, MessageMeta
from tests.broker_access_support import (
    forget_task_context_keys,
    signed_scheduler_task_context,
    signed_task_context,
    use_broker_authority_verifier,
)


@pytest.fixture(autouse=True)
def _gateway_signing_keys():
    forget_task_context_keys()
    use_broker_authority_verifier()
    yield
    forget_task_context_keys()


@pytest.fixture
def manager(tmp_path: Path):
    from types import SimpleNamespace

    return SimpleNamespace(
        id="manager_1",
        team_id="team_control",
        _logger=logging.getLogger("test.command_identity"),
    )


def _signed(context: GatewayContext, *, team_id: str, roles: list[str]) -> GatewayContext:
    signed = signed_task_context(
        context.canonical_user_id, team_id=team_id, roles=tuple(roles)
    )
    return context.model_copy(update={"task_context": signed})


def test_an_unsigned_command_is_refused_whoever_it_claims_to_be(manager) -> None:
    person, refusal = verified_command_person(
        manager,
        MessageMeta(gateway_context=GatewayContext(canonical_user_id="Owner")),
    )

    assert person is None
    assert refusal is not None and refusal.startswith("unsigned_sender")


def test_a_context_the_gateway_did_not_sign_for_this_team_is_refused(manager) -> None:
    by_scheduler_person, by_scheduler_refusal = verified_command_person(
        manager,
        MessageMeta(
            gateway_context=GatewayContext(
                canonical_user_id="Owner",
                task_context=signed_scheduler_task_context(
                    "Owner", team_id=manager.team_id, roles=("owner",)
                ),
            )
        ),
    )
    other_team_person, other_team_refusal = verified_command_person(
        manager,
        MessageMeta(
            gateway_context=GatewayContext(
                canonical_user_id="Owner",
                task_context=signed_task_context(
                    "Owner", team_id="another_team", roles=("owner",)
                ),
            )
        ),
    )

    assert (by_scheduler_person, by_scheduler_refusal) == (None, "sender_not_gateway")
    assert other_team_person is None
    assert other_team_refusal is not None and other_team_refusal.startswith("unsigned_sender")


def test_the_signed_person_wins_over_a_claimed_one(manager, caplog) -> None:
    signed_member = _signed(
        GatewayContext(canonical_user_id="Member"),
        team_id=manager.team_id,
        roles=["member"],
    )
    spoofed_context = signed_member.model_copy(update={"canonical_user_id": "Owner"})

    with caplog.at_level(logging.WARNING, logger="test.command_identity"):
        person, refusal = verified_command_person(
            manager, MessageMeta(gateway_context=spoofed_context)
        )

    assert refusal is None
    assert person is not None
    assert person.canonical_user_id == "Member"
    assert person.roles == ("member",)
    assert "event=manager_command_person_mismatch" in caplog.text


def test_an_inactive_or_roleless_signed_person_is_refused(manager) -> None:
    roleless = _signed(
        GatewayContext(canonical_user_id="Departed"),
        team_id=manager.team_id,
        roles=[],
    )

    person, refusal = verified_command_person(
        manager, MessageMeta(gateway_context=roleless)
    )

    assert (person, refusal) == (None, "active_team_membership_required")
