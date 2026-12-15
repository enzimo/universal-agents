"""Phase 6 Step 6.1 conformance tests for Protocol 1.2 contract & wire rules."""

from __future__ import annotations

import json
from datetime import datetime, timezone

import pytest

from custom_messages.wire.frame import FrameRefused, Receiver, sign_frame, verify_frame
from custom_messages.wire.kinds import PROTOCOL
from custom_messages.wire.trust import FederationQuotas, sign_state
from tests import message_contract_support as fixtures

NOW = datetime(2026, 10, 22, 4, 30, 1, tzinfo=timezone.utc)


def _signed_team_link(
    *,
    from_team: str = "team_example",
    to_team: str = "team_other",
    kinds: list[str] | None = None,
    expires_at: str = "2027-10-01T00:00:00.000Z",
    sequence: int = 1,
) -> bytes:
    doc = {
        "record": "team_link",
        "protocol": PROTOCOL,
        "key": f"team_link.{from_team}.{to_team}",
        "writer": {
            "type": "authority",
            "installation": "install_example",
            "key_id": "test-authority-key-1",
        },
        "sequence": sequence,
        "issued_at": "2026-10-01T00:00:00.000Z",
        "body": {
            "link_id": f"tl_{from_team}_{to_team}_{sequence}",
            "installation": "install_example",
            "from_team": from_team,
            "to_team": to_team,
            "kinds": kinds or ["task.stop", "task.request", "task.result"],
            "quotas": {
                "messages_per_hour": 250,
                "max_queued_bytes": 4_194_304,
                "max_dead_letter_copies": 50,
            },
            "issued_at": "2026-10-01T00:00:00.000Z",
            "expires_at": expires_at,
        },
        "algorithm": "ed25519",
    }
    signed = sign_state(doc, fixtures.private_key("test-authority-key-1"))
    return json.dumps(signed, separators=(",", ":")).encode("utf-8")


def _verify(raw: bytes, frame: dict, trust, receiver: Receiver):
    return verify_frame(
        raw,
        trust=trust,
        receiver=receiver,
        arrived_on=frame["subject"],
        now=NOW,
        replay=lambda _key: None,
        headers={
            "UA-Kind": frame["kind"],
            "UA-Id": frame["message_id"],
            "Nats-Msg-Id": frame["idempotency_key"],
        },
    )


def test_protocol_is_1_2() -> None:
    major, minor = (int(part) for part in PROTOCOL.split(".", 1))
    assert (major, minor) >= (1, 2)


def test_team_link_lifts_same_installation_cross_team_check_for_lead_only() -> None:
    trust = fixtures.trust_store()
    # Without a team_link, lead -> team_other is refused at /audience/team.
    frame = fixtures.example_frame("task.stop", "basic")
    frame["audience"]["team"] = "team_other"
    frame["subject"] = "ua.v1.team_other.lead-host-1.work.control.researcher-2"
    raw = json.dumps(sign_frame(frame, fixtures.private_key("test-lead-key-1"))).encode("utf-8")
    receiver = Receiver("install_example", "team_other", "agent", "researcher-2", "worker-host-1")

    with pytest.raises(FrameRefused) as no_link:
        _verify(raw, frame, trust, receiver)
    assert (no_link.value.code, no_link.value.at) == ("wrong_sender", "/audience/team")

    # Add a signed team_link from team_example -> team_other allowing task.stop.
    assert trust.add(_signed_team_link(kinds=["task.stop"]), now=NOW)
    link = trust.team_link("team_example", "team_other")
    assert link is not None
    assert link.quotas == FederationQuotas(250, 4_194_304, 50)

    # Now lead -> team_other succeeds!
    verified = _verify(raw, frame, trust, receiver)
    assert verified.frame.audience.team == "team_other"

    # Unagreed kind (task.request) is refused at /kind!
    req_frame = fixtures.example_frame("task.request", "delegation")
    req_frame["audience"]["team"] = "team_other"
    req_frame["subject"] = "ua.v1.team_other.lead-host-1.work.agent.researcher-2"
    req_frame.pop("authority", None)
    req_raw = json.dumps(sign_frame(req_frame, fixtures.private_key("test-lead-key-1"))).encode("utf-8")
    with pytest.raises(FrameRefused) as bad_kind:
        _verify(req_raw, req_frame, trust, receiver)
    assert (bad_kind.value.code, bad_kind.value.at) == ("wrong_sender", "/kind")


def test_team_link_rejects_self_link_and_installation_local_kinds() -> None:
    trust = fixtures.trust_store()
    with pytest.raises(FrameRefused) as self_err:
        trust.add(_signed_team_link(from_team="team_example", to_team="team_example"), now=NOW)
    assert (self_err.value.code, self_err.value.at) == ("invalid_body", "/body/to_team")

    with pytest.raises(FrameRefused) as access_err:
        trust.add(_signed_team_link(kinds=["access.request"]), now=NOW)
    assert (access_err.value.code, access_err.value.at) == ("invalid_body", "/body/kinds/0")


def test_agreement_extended_fields_and_peer_teams_enforcement() -> None:
    trust = fixtures.trust_store()
    agr_doc = {
        "record": "agreement",
        "protocol": PROTOCOL,
        "key": "agreement.install_peer",
        "writer": {
            "type": "authority",
            "installation": "install_example",
            "key_id": "test-authority-key-1",
        },
        "sequence": 99,
        "issued_at": "2026-10-01T00:00:00.000Z",
        "body": {
            "agreement_id": "agr_install_peer_99",
            "installation": "install_example",
            "peer": "install_peer",
            "authority_keys": [
                {
                    "key_id": "test-peer-authority-key-1",
                    "public_key": "C0eCPnEJXdWb54rCccV27zifh7ZFYasHz5pOvNAtIEE",
                }
            ],
            "teams": ["team_example"],
            "peer_teams": ["team_allowed_peer"],
            "kinds": ["task.stop"],
            "contract_sha256": "c734d95cdcb5b0081997c039906cf13cf3eeef0e0ef105160fb1138c5f6a2f60",
            "quotas": {
                "messages_per_hour": 1000,
                "max_queued_bytes": 10_485_760,
                "max_dead_letter_copies": 200,
            },
            "peer_endpoint": "tls://peer.example:7422",
            "issued_at": "2026-10-01T00:00:00.000Z",
            "expires_at": "2027-10-01T00:00:00.000Z",
        },
        "algorithm": "ed25519",
    }
    raw_agr = json.dumps(sign_state(agr_doc, fixtures.private_key("test-authority-key-1"))).encode("utf-8")
    assert trust.add(raw_agr, now=NOW)
    agr = trust.agreement("install_peer")
    assert agr is not None
    assert agr.contract_sha256 == "c734d95cdcb5b0081997c039906cf13cf3eeef0e0ef105160fb1138c5f6a2f60"
    assert agr.quotas == FederationQuotas(1000, 10_485_760, 200)
    assert agr.peer_teams == frozenset({"team_allowed_peer"})
    assert agr.peer_endpoint == "tls://peer.example:7422"

    # Peer frame from team_peer (not in peer_teams) must be refused at /issuer/team!
    peer_frame = fixtures.example_frame("task.stop", "from-peer")
    peer_raw = json.dumps(peer_frame).encode("utf-8")
    receiver = Receiver("install_example", "team_example", "agent", "researcher-2", "worker-host-1")
    with pytest.raises(FrameRefused) as bad_peer_team:
        _verify(peer_raw, peer_frame, trust, receiver)
    assert (bad_peer_team.value.code, bad_peer_team.value.at) == ("wrong_sender", "/issuer/team")


def test_work_context_accepts_peer_person_and_outside_party() -> None:
    trust = fixtures.trust_store()
    req = fixtures.example_frame("task.request", "delegation")
    req.pop("authority", None)
    req["body"]["work"]["origin"] = "other_team"
    req["body"]["work"]["peer_person"] = {
        "installation": "install_peer",
        "person_ref": "person_ref_peer_42",
        "display_name": "Peer Requester",
    }
    raw = json.dumps(sign_frame(req, fixtures.private_key("test-lead-key-1"))).encode("utf-8")
    receiver = Receiver("install_example", "team_example", "agent", "researcher-2", "worker-host-1")
    verified = _verify(raw, req, trust, receiver)
    assert verified.body.work.peer_person.installation == "install_peer"
    assert verified.body.work.peer_person.person_ref == "person_ref_peer_42"

    req2 = fixtures.example_frame("task.request", "delegation")
    req2.pop("authority", None)
    req2["body"]["work"]["origin"] = "outside_agent"
    req2["body"]["work"]["outside_party"] = {
        "adapter_id": "a2a-partner-1",
        "party_id": "ext_a2a_1",
        "protocol": "a2a",
        "display_name": "Partner Research Team",
    }
    raw2 = json.dumps(sign_frame(req2, fixtures.private_key("test-lead-key-1"))).encode("utf-8")
    verified2 = _verify(raw2, req2, trust, receiver)
    assert verified2.body.work.outside_party.protocol == "a2a"
    assert verified2.body.work.outside_party.party_id == "ext_a2a_1"
