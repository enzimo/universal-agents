"""Unit tests for FederationStore security invariants and input validation."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from installation_authority.federation import (
    DEFAULT_QUOTAS,
    FederationStore,
    validate_narrowed_federation_scope,
)

NOW = datetime(2026, 12, 25, 12, 0, 0, tzinfo=timezone.utc)
VALID_PUBKEY = "A" * 43


def _store(tmp_path: Path) -> FederationStore:
    return FederationStore(
        tmp_path / "federation.json",
        installation="inst_local",
        local_authority_public_key=VALID_PUBKEY,
    )


def _base_scope(**overrides: object) -> dict[str, object]:
    scope: dict[str, object] = {
        "teams": ["team_a"],
        "peer_teams": ["peer_t1", "peer_t2"],
        "kinds": ["task.request", "task.result"],
        "quotas": dict(DEFAULT_QUOTAS),
    }
    scope.update(overrides)
    return scope


def test_unpinned_single_use_invite_cannot_be_replayed_while_pending_confirm(tmp_path: Path) -> None:
    store = _store(tmp_path)
    invite, secret = store.create_invite(
        scope=_base_scope(),
        ttl_seconds=3600,
        actor_person_id="p-admin",
        now=NOW,
    )
    first_outcome, first_rec, _ = store.propose_pairing(
        peer="inst_peer_1",
        peer_endpoint="tls://peer1.example:7422",
        authority_keys=[{"key_id": "k1", "public_key": VALID_PUBKEY}],
        scope=_base_scope(),
        now=NOW,
        invite={"invite_id": invite["invite_id"], "secret": secret},
    )
    assert first_outcome == "ok"
    assert first_rec is not None and first_rec["state"] == "pending"

    replay_outcome, replay_rec, _ = store.propose_pairing(
        peer="inst_peer_2",
        peer_endpoint="tls://peer2.example:7422",
        authority_keys=[{"key_id": "k2", "public_key": VALID_PUBKEY}],
        scope=_base_scope(),
        now=NOW,
        invite={"invite_id": invite["invite_id"], "secret": secret},
    )
    assert replay_outcome == "invite_used"
    assert replay_rec is None
    assert len(store.list_pairings()) == 1


def test_validate_narrowed_federation_scope_blocks_dropping_peer_teams() -> None:
    requested = _base_scope(peer_teams=["peer_t1"])

    omitted = _base_scope()
    omitted.pop("peer_teams")
    assert validate_narrowed_federation_scope(requested, omitted) is not None

    cleared = _base_scope(peer_teams=[])
    assert validate_narrowed_federation_scope(requested, cleared) is not None

    widened = _base_scope(peer_teams=["peer_t1", "peer_t2"])
    assert validate_narrowed_federation_scope(requested, widened) is not None

    narrowed = _base_scope(peer_teams=["peer_t1"])
    assert validate_narrowed_federation_scope(requested, narrowed) is None


def test_decide_external_peer_blocks_widening_empty_standing_tools_and_unknown_decision(tmp_path: Path) -> None:
    store = _store(tmp_path)
    outcome, peer, _ = store.propose_external_peer(
        adapter_id="a2a-partner",
        protocol="a2a",
        display_name="Partner",
        agent_card_url="https://partner.example/.well-known/agent-card.json",
        agent_card_sha256="A" * 43,
        direction="outbound",
        teams=["team_a"],
        now=NOW,
        standing_tools=None,
    )
    assert outcome == "ok" and peer is not None
    peer_id = peer["peer_id"]

    # Request named no standing_tools: approval cannot introduce arbitrary tools.
    widen_outcome, widen_rec, _ = store.decide_external_peer(
        peer_id,
        decision="approve",
        actor_person_id="p-admin",
        now=NOW,
        standing_tools=["fn:shell"],
    )
    assert widen_outcome == "invalid_scope"
    assert widen_rec is None

    # Unknown decision string must not silently deny the pending peer.
    bad_dec, _, _ = store.decide_external_peer(
        peer_id,
        decision="defer",
        actor_person_id="p-admin",
        now=NOW,
    )
    assert bad_dec == "invalid_scope"
    assert store.list_external_peers(states=["pending"])[0]["peer_id"] == peer_id


def test_propose_pairing_decide_pairing_and_team_link_input_validation(tmp_path: Path) -> None:
    store = _store(tmp_path)

    # Empty or malformed authority_keys return invalid_scope cleanly instead of crashing.
    empty_keys = store.propose_pairing(
        peer="inst_peer",
        peer_endpoint="tls://peer.example:7422",
        authority_keys=[],
        scope=_base_scope(),
        now=NOW,
    )
    assert empty_keys[0] == "invalid_scope"

    bad_keys = store.propose_pairing(
        peer="inst_peer",
        peer_endpoint="tls://peer.example:7422",
        authority_keys=[{"key_id": "k1", "public_key": "not valid base64!!!"}],
        scope=_base_scope(),
        now=NOW,
    )
    assert bad_keys[0] == "invalid_scope"

    # Unknown decision on pairing does not silently deny it.
    ok_prop, pairing, _ = store.propose_pairing(
        peer="inst_peer",
        peer_endpoint="tls://peer.example:7422",
        authority_keys=[{"key_id": "k1", "public_key": VALID_PUBKEY}],
        scope=_base_scope(),
        now=NOW,
    )
    assert ok_prop == "ok" and pairing is not None
    bad_dec = store.decide_pairing(
        pairing["pairing_id"],
        decision="maybe",
        actor_person_id="p-admin",
        now=NOW,
    )
    assert bad_dec[0] == "invalid_scope"
    assert store.list_pairings(states=["pending"])[0]["pairing_id"] == pairing["pairing_id"]

    # Non-positive or boolean ttl_seconds on team links are rejected.
    for bad_ttl in (0, -60, False, True):
        res = store.set_team_link(
            from_team="team_a",
            to_team="team_b",
            kinds=["task.request"],
            ttl_seconds=bad_ttl,
            actor_person_id="p-admin",
            now=NOW,
        )
        assert res[0] == "invalid_scope"
