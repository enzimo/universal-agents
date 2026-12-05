"""Unit tests for GuidanceStatusProofV1, SignedGuidanceStatusProofV1, and Ed25519 identity helpers."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

import pytest
from pydantic import ValidationError

from access_control import identity
from access_control.identity import (
    GUIDANCE_STATUS_PROOF_LIFETIME,
    ISSUER_GATEWAY,
    ISSUER_SCHEDULER,
    ContextSigner,
    ContextVerifier,
    IdentityRejected,
    generate_signing_key,
    guidance_delivery_digest,
    verify_keys_value,
)
from custom_messages.contracts.access_v2 import (
    GuidanceStatusProofV1,
    SignedGuidanceStatusProofV1,
    SignedSchedulePermitV1,
    SignedTaskContextV1,
)
from custom_messages.contracts.envelope_v1 import MessageEnvelope
from custom_messages.contracts.routing_v1 import MessageHeader, MessageMeta
from custom_messages.contracts.task_v1 import TaskSteering
from custom_messages.enums import (
    TaskSteeringStatus,
    TaskSteeringStatusCode,
    TaskSteeringType,
)

TEAM = "team_alpha"
AGENT_ID = "agent_lead_1"
CORRELATION_ID = "corr_guidance_1"
STEERING_CONTEXT_ID = "message_context_0123456789abcdef0123456789abcdef"
DELIVERY_DIGEST = "a" * 64
TARGET_TASK_ID = "task_id_123456789abc"
NOW = datetime(2026, 12, 5, 12, 0, 0, tzinfo=timezone.utc)


def _keypair() -> tuple[ContextSigner, ContextSigner, ContextVerifier]:
    scheduler_secret, scheduler_pub = generate_signing_key(ISSUER_SCHEDULER)
    gateway_secret, gateway_pub = generate_signing_key(ISSUER_GATEWAY)
    verifier = ContextVerifier.from_value(verify_keys_value([scheduler_pub, gateway_pub]))
    return (
        ContextSigner.from_value(ISSUER_SCHEDULER, scheduler_secret),
        ContextSigner.from_value(ISSUER_GATEWAY, gateway_secret),
        verifier,
    )


def _issue(
    signer: ContextSigner,
    *,
    team_id: str = TEAM,
    agent_id: str = AGENT_ID,
    correlation_id: str = CORRELATION_ID,
    steering_context_id: str = STEERING_CONTEXT_ID,
    delivery_digest: str = DELIVERY_DIGEST,
    target_task_id: str | None = TARGET_TASK_ID,
    status: TaskSteeringStatus = TaskSteeringStatus.ACCEPTED,
    status_code: TaskSteeringStatusCode | None = None,
    status_reason: str | None = "Proactive guidance accepted.",
    lifetime: timedelta = GUIDANCE_STATUS_PROOF_LIFETIME,
    now: datetime = NOW,
) -> SignedGuidanceStatusProofV1:
    return signer.issue_guidance_status(
        team_id=team_id,
        agent_id=agent_id,
        correlation_id=correlation_id,
        steering_context_id=steering_context_id,
        delivery_digest=delivery_digest,
        target_task_id=target_task_id,
        status=status,
        status_code=status_code,
        status_reason=status_reason,
        lifetime=lifetime,
        now=now,
    )


def test_guidance_status_proof_round_trip_and_wire_envelope() -> None:
    scheduler, _gateway, verifier = _keypair()
    signed = _issue(
        scheduler,
        status=TaskSteeringStatus.STALE,
        status_code=TaskSteeringStatusCode.TARGET_TASK_TERMINAL,
        status_reason="Target task is already terminal.",
    )

    verified = verifier.verify_guidance_status(signed, team_id=TEAM, now=NOW + timedelta(minutes=1))
    assert verified == signed.proof
    assert verified.record_kind == "guidance_status_proof"
    assert verified.issuer == ISSUER_SCHEDULER
    assert verified.agent_id == AGENT_ID
    assert verified.correlation_id == CORRELATION_ID
    assert verified.steering_context_id == STEERING_CONTEXT_ID
    assert verified.delivery_digest == DELIVERY_DIGEST
    assert verified.target_task_id == TARGET_TASK_ID
    assert verified.status is TaskSteeringStatus.STALE
    assert verified.status_code is TaskSteeringStatusCode.TARGET_TASK_TERMINAL
    assert verified.status_reason == "Target task is already terminal."
    assert verified.expires_at_utc == NOW + GUIDANCE_STATUS_PROOF_LIFETIME

    envelope = MessageEnvelope(
        msg_header=MessageHeader(from_agent_id=AGENT_ID, to_routing_path="gateway_reply"),
        msg_meta=MessageMeta(msg_correlation_id=CORRELATION_ID),
        msg_content=TaskSteering(
            steering_type=TaskSteeringType.STATUS,
            target_task_id=TARGET_TASK_ID,
            status=TaskSteeringStatus.STALE,
            status_code=TaskSteeringStatusCode.TARGET_TASK_TERMINAL,
            status_reason="Target task is already terminal.",
            status_proof=signed,
        ),
    )
    decoded = MessageEnvelope.model_validate_json(envelope.model_dump_json())
    assert isinstance(decoded.msg_content, TaskSteering)
    assert decoded.msg_content.status_proof == signed
    assert verifier.verify_guidance_status(decoded.msg_content.status_proof, team_id=TEAM, now=NOW) == verified
    assert verifier.verify_guidance_status(signed.model_dump(mode="json"), team_id=TEAM, now=NOW) == verified


def test_verifier_has_issuer() -> None:
    _sched_secret, sched_pub = generate_signing_key(ISSUER_SCHEDULER)
    _gw_secret, gw_pub = generate_signing_key(ISSUER_GATEWAY)

    gateway_only = ContextVerifier.from_value(verify_keys_value([gw_pub]))
    assert gateway_only.has_issuer(ISSUER_GATEWAY) is True
    assert gateway_only.has_issuer(ISSUER_SCHEDULER) is False

    both = ContextVerifier.from_value(verify_keys_value([gw_pub, sched_pub]))
    assert both.has_issuer(ISSUER_GATEWAY) is True
    assert both.has_issuer(ISSUER_SCHEDULER) is True
    assert ContextVerifier.from_value("").has_issuer(ISSUER_SCHEDULER) is False


def test_rejects_missing_unknown_key_expired_and_wrong_team() -> None:
    scheduler, _gateway, verifier = _keypair()
    signed = _issue(scheduler)

    with pytest.raises(IdentityRejected, match="no signed proof"):
        verifier.verify_guidance_status(None, team_id=TEAM, now=NOW)

    other_secret, _other_pub = generate_signing_key(ISSUER_SCHEDULER)
    unknown_signed = _issue(ContextSigner.from_value(ISSUER_SCHEDULER, other_secret))
    with pytest.raises(IdentityRejected, match="unknown key"):
        verifier.verify_guidance_status(unknown_signed, team_id=TEAM, now=NOW)

    with pytest.raises(IdentityRejected, match="another team"):
        verifier.verify_guidance_status(signed, team_id="team_other", now=NOW)

    at_expiry = NOW + GUIDANCE_STATUS_PROOF_LIFETIME
    with pytest.raises(IdentityRejected, match="expired"):
        verifier.verify_guidance_status(signed, team_id=TEAM, now=at_expiry)
    with pytest.raises(IdentityRejected, match="expired"):
        verifier.verify_guidance_status(signed, team_id=TEAM, now=at_expiry + timedelta(seconds=1))


def test_only_scheduler_key_can_sign_guidance_status_proof() -> None:
    scheduler, gateway, verifier = _keypair()
    with pytest.raises(ValueError, match="cannot sign a guidance status proof"):
        _issue(gateway)

    genuine = _issue(scheduler)
    forged_by_gateway = SignedGuidanceStatusProofV1(
        proof=genuine.proof,
        key_id=gateway.key_id,
        signature=identity._b64(gateway.private_key.sign(identity._canonical_guidance_status(genuine.proof))),
    )
    with pytest.raises(IdentityRejected, match="Only the scheduler"):
        verifier.verify_guidance_status(forged_by_gateway, team_id=TEAM, now=NOW)


@pytest.mark.parametrize(
    ("field", "mutated_value"),
    [
        ("agent_id", "agent_lead_other"),
        ("correlation_id", "corr_guidance_other"),
        ("steering_context_id", "message_context_fedcba9876543210fedcba9876543210"),
        ("delivery_digest", "b" * 64),
        ("target_task_id", "task_id_other"),
        ("status", TaskSteeringStatus.REJECTED),
        ("status_code", TaskSteeringStatusCode.TARGET_TASK_NOT_FOUND),
        ("status_reason", "Tampered refusal text."),
    ],
)
def test_tampering_any_signed_field_or_signature_fails_verification(field: str, mutated_value: object) -> None:
    scheduler, _gateway, verifier = _keypair()
    signed = _issue(scheduler)
    tampered_proof = signed.proof.model_copy(update={field: mutated_value})
    tampered = SignedGuidanceStatusProofV1(
        proof=tampered_proof,
        key_id=signed.key_id,
        signature=signed.signature,
    )
    with pytest.raises(IdentityRejected, match="does not match"):
        verifier.verify_guidance_status(tampered, team_id=TEAM, now=NOW)

    bad_sig = SignedGuidanceStatusProofV1(
        proof=signed.proof,
        key_id=signed.key_id,
        signature="not-valid-base64!!!",
    )
    with pytest.raises(IdentityRejected, match="does not match"):
        verifier.verify_guidance_status(bad_sig, team_id=TEAM, now=NOW)


def test_domain_and_shape_separation_from_task_context_and_schedule_permit() -> None:
    scheduler, _gateway, verifier = _keypair()
    proof = _issue(scheduler)
    context = scheduler.issue(team_id=TEAM, person_id="usr_ann", schedule_id="sched_1", now=NOW)
    permit = scheduler.issue_permit(team_id=TEAM, schedule_id="sched_1", person_id="usr_ann", now=NOW)

    # Shapes: none of the three envelopes validates as another.
    with pytest.raises(ValueError):
        verifier.verify(proof.model_dump(mode="json"), team_id=TEAM, now=NOW)
    with pytest.raises(ValueError):
        verifier.verify_permit(proof.model_dump(mode="json"), team_id=TEAM, now=NOW)
    with pytest.raises(ValueError):
        verifier.verify_guidance_status(context.model_dump(mode="json"), team_id=TEAM, now=NOW)
    with pytest.raises(ValueError):
        verifier.verify_guidance_status(permit.model_dump(mode="json"), team_id=TEAM, now=NOW)

    # Domains: the same scheduler private key signs each record kind under a
    # distinct domain prefix, so cross-domain signatures never verify.
    key = scheduler.private_key
    for wrong_domain in (identity._DOMAIN, identity._PERMIT_DOMAIN):
        wrongly_signed_proof = SignedGuidanceStatusProofV1(
            proof=proof.proof,
            key_id=proof.key_id,
            signature=identity._b64(key.sign(wrong_domain + identity._canonical_json(proof.proof))),
        )
        with pytest.raises(IdentityRejected, match="does not match"):
            verifier.verify_guidance_status(wrongly_signed_proof, team_id=TEAM, now=NOW)

    context_under_guidance_domain = SignedTaskContextV1(
        context=context.context,
        key_id=context.key_id,
        signature=identity._b64(key.sign(identity._GUIDANCE_STATUS_DOMAIN + identity._canonical_json(context.context))),
    )
    with pytest.raises(IdentityRejected, match="does not match"):
        verifier.verify(context_under_guidance_domain, team_id=TEAM, now=NOW)

    permit_under_guidance_domain = SignedSchedulePermitV1(
        permit=permit.permit,
        key_id=permit.key_id,
        signature=identity._b64(key.sign(identity._GUIDANCE_STATUS_DOMAIN + identity._canonical_json(permit.permit))),
    )
    with pytest.raises(IdentityRejected, match="does not match"):
        verifier.verify_permit(permit_under_guidance_domain, team_id=TEAM, now=NOW)

    assert json.loads(proof.model_dump_json())["proof"]["record_kind"] == "guidance_status_proof"


def test_contract_forbids_extra_fields_and_is_frozen() -> None:
    scheduler, _gateway, _verifier = _keypair()
    signed = _issue(scheduler)

    with pytest.raises(ValidationError):
        GuidanceStatusProofV1.model_validate({**signed.proof.model_dump(mode="json"), "extra_field": 1})
    with pytest.raises(ValidationError):
        SignedGuidanceStatusProofV1.model_validate({**signed.model_dump(mode="json"), "extra_field": 1})
    with pytest.raises(ValidationError):
        signed.proof.status = TaskSteeringStatus.REJECTED  # type: ignore[misc]

    unsigned_steering = TaskSteering(steering_type=TaskSteeringType.STATUS)
    assert unsigned_steering.status_proof is None

    with pytest.raises(ValidationError):
        GuidanceStatusProofV1.model_validate(
            {**signed.proof.model_dump(mode="json"), "delivery_digest": "not-a-sha256"}
        )


def test_guidance_delivery_digest_deterministic_across_json_and_distinct_per_delivery() -> None:
    _scheduler, gateway, _verifier = _keypair()
    first = gateway.issue(
        team_id=TEAM,
        person_id="usr_ann",
        root_task_id=TARGET_TASK_ID,
        conversation_id="conv_1",
        context_id=STEERING_CONTEXT_ID,
        now=NOW,
    )
    second = gateway.issue(
        team_id=TEAM,
        person_id="usr_ann",
        root_task_id=TARGET_TASK_ID,
        conversation_id="conv_1",
        context_id=STEERING_CONTEXT_ID,
        now=NOW + timedelta(microseconds=1),
    )

    first_digest = guidance_delivery_digest(first)
    second_digest = guidance_delivery_digest(second)
    assert len(first_digest) == 64
    assert first_digest != second_digest
    round_tripped = SignedTaskContextV1.model_validate_json(first.model_dump_json())
    assert guidance_delivery_digest(round_tripped) == first_digest
    assert guidance_delivery_digest(first.model_dump(mode="json")) == first_digest
