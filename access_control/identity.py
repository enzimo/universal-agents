"""Signed task contexts: who an agent task works for, verifiably.

The gateway signs a context when it admits a person's task (issuer
``gateway``); the scheduler in the manager runtime signs one when a schedule
fires for its owner (issuer ``scheduler``). The context travels inside
``GatewayContext.task_context``, which the runtime already copies onto every
delegated task, reply and scheduled run, so later hops carry the root context
unchanged and cannot widen it.

Keys are Ed25519. Private keys live only in the gateway and manager processes
(``ACCESS_GATEWAY_SIGNING_KEY``, ``ACCESS_SCHEDULER_SIGNING_KEY``); every
verifier gets the public keys (``ACCESS_CONTEXT_VERIFY_KEYS``). All come from
``team.env`` (``internal_credentials``), which agent-run code cannot read.
The signature covers canonical JSON with a domain prefix, so it cannot be
replayed as any other signed object.

The scheduler key also signs schedule permits (``SchedulePermitV1``): one
standing statement per schedule that its runs work for its owner, so a worker
without the key can start runs without asking the manager each time
(``custom_agents.schedule_permits``, checked by ``access_control.task_identity``).
It also signs the team lead's guidance status proofs (``GuidanceStatusProofV1``),
so the gateway can verify with ``ACCESS_CONTEXT_VERIFY_KEYS`` that a
``TaskSteering(STATUS)`` reply came from the current team lead's runtime for
that exact guidance message. Each record kind is signed under its own domain
prefix and names its own ``record_kind``, so task contexts, schedule permits,
and guidance status proofs never verify as one another.
"""

from __future__ import annotations

import base64
import json
import logging
import os
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Mapping

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat

from custom_messages.contracts.access_v2 import (
    GuidanceStatusProofV1,
    SchedulePermitV1,
    SignedGuidanceStatusProofV1,
    SignedSchedulePermitV1,
    SignedTaskContextV1,
    TaskContextV1,
    contract_digest,
)
from custom_messages.enums import TaskSteeringStatus, TaskSteeringStatusCode
from id_generation import new_id

logger = logging.getLogger(__name__)

ENV_GATEWAY_SIGNING_KEY = "ACCESS_GATEWAY_SIGNING_KEY"
ENV_SCHEDULER_SIGNING_KEY = "ACCESS_SCHEDULER_SIGNING_KEY"
ENV_VERIFY_KEYS = "ACCESS_CONTEXT_VERIFY_KEYS"
ISSUER_GATEWAY = "gateway"
ISSUER_SCHEDULER = "scheduler"
DEFAULT_CONTEXT_LIFETIME = timedelta(days=7)
# A schedule permit lasts 30 days; the manager renews it in its last 7.
SCHEDULE_PERMIT_LIFETIME = timedelta(days=30)
# A guidance status proof covers one status reply (inline or late delivery).
GUIDANCE_STATUS_PROOF_LIFETIME = timedelta(hours=24)
_DOMAIN = b"ua-task-context-v1\x00"
_PERMIT_DOMAIN = b"ua-schedule-permit-v1\x00"
_GUIDANCE_STATUS_DOMAIN = b"ua-guidance-status-v1\x00"


class IdentityRejected(PermissionError):
    """A signed identity record is missing, forged, expired, or from an unknown issuer."""


def _canonical_json(record: TaskContextV1 | SchedulePermitV1 | GuidanceStatusProofV1) -> bytes:
    return json.dumps(record.model_dump(mode="json"), sort_keys=True, separators=(",", ":")).encode("utf-8")


def _canonical(context: TaskContextV1) -> bytes:
    return _DOMAIN + _canonical_json(context)


def _canonical_permit(permit: SchedulePermitV1) -> bytes:
    return _PERMIT_DOMAIN + _canonical_json(permit)


def _canonical_guidance_status(proof: GuidanceStatusProofV1) -> bytes:
    return _GUIDANCE_STATUS_DOMAIN + _canonical_json(proof)


def guidance_delivery_digest(signed_context: SignedTaskContextV1 | Mapping[str, object]) -> str:
    """SHA-256 hex digest of one gateway-signed task context delivery.

    Each guidance delivery re-signs ``GatewayContext.task_context`` with a
    fresh ``issued_at_utc`` and Ed25519 signature. Binding a
    ``GuidanceStatusProofV1`` to this digest ties the lead's status proof to
    the exact delivery it answered so a saved proof from an earlier attempt
    cannot be replayed onto a later resend.
    """

    envelope = (
        signed_context
        if isinstance(signed_context, SignedTaskContextV1)
        else SignedTaskContextV1.model_validate(signed_context)
    )
    return contract_digest(envelope.model_dump(mode="json"))


def _b64(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")


def _unb64(text: str) -> bytes:
    return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))


def generate_signing_key(issuer: str) -> tuple[str, dict[str, str]]:
    """A new private key value for team.env and its public verification entry."""

    private = Ed25519PrivateKey.generate()
    key_id = f"{issuer}-{new_id('key').split('_')[-1][:12]}"
    seed = private.private_bytes_raw()
    public = private.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw)
    return f"{key_id}:{_b64(seed)}", {"key_id": key_id, "issuer": issuer, "public_key": _b64(public)}


@dataclass(frozen=True)
class ContextSigner:
    issuer: str
    key_id: str
    private_key: Ed25519PrivateKey

    @classmethod
    def from_value(cls, issuer: str, value: str) -> "ContextSigner":
        key_id, _, seed = str(value or "").strip().partition(":")
        if not key_id or not seed:
            raise ValueError(f"The {issuer} signing key is not in '<key_id>:<base64>' form.")
        return cls(issuer, key_id, Ed25519PrivateKey.from_private_bytes(_unb64(seed)))

    @classmethod
    def from_env(cls, issuer: str, env: Mapping[str, str] | None = None) -> "ContextSigner | None":
        source = os.environ if env is None else env
        name = ENV_GATEWAY_SIGNING_KEY if issuer == ISSUER_GATEWAY else ENV_SCHEDULER_SIGNING_KEY
        value = str(source.get(name) or "").strip()
        return cls.from_value(issuer, value) if value else None

    def sign(self, context: TaskContextV1) -> SignedTaskContextV1:
        if context.issuer != self.issuer:
            raise ValueError(f"A {self.issuer} key cannot sign a {context.issuer} context.")
        return SignedTaskContextV1(
            context=context, key_id=self.key_id, signature=_b64(self.private_key.sign(_canonical(context)))
        )

    def issue(
        self,
        *,
        team_id: str,
        person_id: str | None,
        person_roles: tuple[str, ...] = (),
        root_task_id: str | None = None,
        conversation_id: str | None = None,
        schedule_id: str | None = None,
        context_id: str | None = None,
        lifetime: timedelta = DEFAULT_CONTEXT_LIFETIME,
        now: datetime | None = None,
    ) -> SignedTaskContextV1:
        """A signed context with a new random id, or ``context_id`` for one bound to a single message.

        The gateway binds the context of each request, guidance message (with
        or without files) and question answer to that message
        (``access_control.ownership.request_context_id``,
        ``steering_context_id``, ``answer_context_id``).
        """

        issued = now or datetime.now(timezone.utc)
        return self.sign(
            TaskContextV1(
                context_id=context_id or new_id("task_context"),
                issuer=self.issuer,
                team_id=team_id,
                person_id=person_id,
                person_roles=tuple(sorted(set(person_roles))),
                root_task_id=root_task_id,
                conversation_id=conversation_id,
                schedule_id=schedule_id,
                issued_at_utc=issued,
                expires_at_utc=issued + lifetime,
            )
        )

    def issue_permit(
        self,
        *,
        team_id: str,
        schedule_id: str,
        person_id: str | None,
        lifetime: timedelta = SCHEDULE_PERMIT_LIFETIME,
        now: datetime | None = None,
    ) -> SignedSchedulePermitV1:
        """A schedule permit (module docstring); only the scheduler signs them."""

        if self.issuer != ISSUER_SCHEDULER:
            raise ValueError(f"A {self.issuer} key cannot sign a schedule permit.")
        issued = now or datetime.now(timezone.utc)
        permit = SchedulePermitV1(
            permit_id=new_id("schedule_permit"),
            issuer=ISSUER_SCHEDULER,
            team_id=team_id,
            schedule_id=schedule_id,
            person_id=person_id,
            issued_at_utc=issued,
            expires_at_utc=issued + lifetime,
        )
        return SignedSchedulePermitV1(
            permit=permit, key_id=self.key_id, signature=_b64(self.private_key.sign(_canonical_permit(permit)))
        )

    def issue_guidance_status(
        self,
        *,
        team_id: str,
        agent_id: str,
        correlation_id: str,
        steering_context_id: str,
        delivery_digest: str,
        target_task_id: str | None,
        status: TaskSteeringStatus,
        status_code: TaskSteeringStatusCode | None = None,
        status_reason: str | None = None,
        lifetime: timedelta = GUIDANCE_STATUS_PROOF_LIFETIME,
        now: datetime | None = None,
    ) -> SignedGuidanceStatusProofV1:
        """A guidance status proof (module docstring); only the manager's scheduler key signs them."""

        if self.issuer != ISSUER_SCHEDULER:
            raise ValueError(f"A {self.issuer} key cannot sign a guidance status proof.")
        issued = now or datetime.now(timezone.utc)
        proof = GuidanceStatusProofV1(
            issuer=ISSUER_SCHEDULER,
            team_id=team_id,
            agent_id=agent_id,
            correlation_id=correlation_id,
            steering_context_id=steering_context_id,
            delivery_digest=delivery_digest,
            target_task_id=target_task_id,
            status=status,
            status_code=status_code,
            status_reason=status_reason,
            issued_at_utc=issued,
            expires_at_utc=issued + lifetime,
        )
        return SignedGuidanceStatusProofV1(
            proof=proof,
            key_id=self.key_id,
            signature=_b64(self.private_key.sign(_canonical_guidance_status(proof))),
        )


def _check_signature(public_key: Ed25519PublicKey, signature: str, signed_bytes: bytes, what: str) -> None:
    try:
        public_key.verify(_unb64(signature), signed_bytes)
    except (InvalidSignature, ValueError) as exc:
        raise IdentityRejected(f"The {what} signature does not match; it was changed or forged.") from exc


@dataclass(frozen=True)
class ContextVerifier:
    keys: Mapping[str, tuple[str, Ed25519PublicKey]]  # key id -> (issuer, public key)

    @classmethod
    def from_value(cls, raw: str) -> "ContextVerifier":
        entries = json.loads(raw) if str(raw or "").strip() else []
        keys: dict[str, tuple[str, Ed25519PublicKey]] = {}
        for entry in entries:
            keys[str(entry["key_id"])] = (
                str(entry["issuer"]),
                Ed25519PublicKey.from_public_bytes(_unb64(str(entry["public_key"]))),
            )
        return cls(keys)

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> "ContextVerifier":
        source = os.environ if env is None else env
        return cls.from_value(str(source.get(ENV_VERIFY_KEYS) or ""))

    def has_issuer(self, issuer: str) -> bool:
        """Whether at least one verification key is loaded for ``issuer``."""

        return any(entry_issuer == issuer for entry_issuer, _ in self.keys.values())

    def verify(
        self,
        signed: SignedTaskContextV1 | Mapping[str, object] | None,
        *,
        team_id: str | None = None,
        now: datetime | None = None,
        check_expiry: bool = True,
    ) -> TaskContextV1:
        """The verified context; ``check_expiry=False`` only for reading an old
        context's facts, never for authorizing with it."""

        if signed is None:
            raise IdentityRejected("The task has no signed context, so nobody vouches for who it works for.")
        envelope = signed if isinstance(signed, SignedTaskContextV1) else SignedTaskContextV1.model_validate(signed)
        known = self.keys.get(envelope.key_id)
        if known is None:
            raise IdentityRejected(f"The task context was signed with an unknown key ({envelope.key_id}).")
        issuer, public_key = known
        if envelope.context.issuer != issuer:
            raise IdentityRejected("The task context names a different issuer than its key.")
        _check_signature(public_key, envelope.signature, _canonical(envelope.context), "task context")
        moment = now or datetime.now(timezone.utc)
        if check_expiry and moment >= envelope.context.expires_at_utc:
            raise IdentityRejected("The task context has expired.")
        if team_id is not None and envelope.context.team_id != team_id:
            raise IdentityRejected("The task context belongs to another team.")
        return envelope.context

    def verify_permit(
        self,
        signed: SignedSchedulePermitV1 | Mapping[str, object] | None,
        *,
        team_id: str,
        now: datetime | None = None,
        check_expiry: bool = True,
    ) -> SchedulePermitV1:
        """Verify the scheduler's signature and team.

        ``check_expiry=False`` reads historical facts only, never authority
        to start work or call tools, like ``verify`` for task contexts.
        """

        if signed is None:
            raise IdentityRejected("The scheduled run has no schedule permit.")
        envelope = (
            signed if isinstance(signed, SignedSchedulePermitV1) else SignedSchedulePermitV1.model_validate(signed)
        )
        known = self.keys.get(envelope.key_id)
        if known is None:
            raise IdentityRejected(f"The schedule permit was signed with an unknown key ({envelope.key_id}).")
        issuer, public_key = known
        if issuer != ISSUER_SCHEDULER or envelope.permit.issuer != issuer:
            raise IdentityRejected("Only the scheduler's key signs schedule permits.")
        _check_signature(public_key, envelope.signature, _canonical_permit(envelope.permit), "schedule permit")
        if check_expiry and (now or datetime.now(timezone.utc)) >= envelope.permit.expires_at_utc:
            raise IdentityRejected("The schedule permit has expired.")
        if envelope.permit.team_id != team_id:
            raise IdentityRejected("The schedule permit belongs to another team.")
        return envelope.permit

    def verify_guidance_status(
        self,
        signed: SignedGuidanceStatusProofV1 | Mapping[str, object] | None,
        *,
        team_id: str,
        now: datetime | None = None,
    ) -> GuidanceStatusProofV1:
        """Verify the manager's scheduler signature, expiry, and team on a guidance status proof."""

        if signed is None:
            raise IdentityRejected("The guidance status reply has no signed proof.")
        envelope = (
            signed
            if isinstance(signed, SignedGuidanceStatusProofV1)
            else SignedGuidanceStatusProofV1.model_validate(signed)
        )
        known = self.keys.get(envelope.key_id)
        if known is None:
            raise IdentityRejected(f"The guidance status proof was signed with an unknown key ({envelope.key_id}).")
        issuer, public_key = known
        if issuer != ISSUER_SCHEDULER or envelope.proof.issuer != issuer:
            raise IdentityRejected("Only the scheduler's key signs guidance status proofs.")
        _check_signature(
            public_key,
            envelope.signature,
            _canonical_guidance_status(envelope.proof),
            "guidance status proof",
        )
        if (now or datetime.now(timezone.utc)) >= envelope.proof.expires_at_utc:
            raise IdentityRejected("The guidance status proof has expired.")
        if envelope.proof.team_id != team_id:
            raise IdentityRejected("The guidance status proof belongs to another team.")
        return envelope.proof


def public_entry(issuer: str, value: str) -> dict[str, str]:
    """The verification entry for a private key value from team.env."""

    signer = ContextSigner.from_value(issuer, value)
    public = signer.private_key.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw)
    return {"key_id": signer.key_id, "issuer": issuer, "public_key": _b64(public)}


def verify_keys_value(entries: list[dict[str, str]]) -> str:
    return json.dumps(sorted(entries, key=lambda entry: entry["key_id"]), separators=(",", ":"))


__all__ = [
    "ContextSigner",
    "ContextVerifier",
    "DEFAULT_CONTEXT_LIFETIME",
    "ENV_GATEWAY_SIGNING_KEY",
    "ENV_SCHEDULER_SIGNING_KEY",
    "ENV_VERIFY_KEYS",
    "GUIDANCE_STATUS_PROOF_LIFETIME",
    "ISSUER_GATEWAY",
    "ISSUER_SCHEDULER",
    "IdentityRejected",
    "SCHEDULE_PERMIT_LIFETIME",
    "generate_signing_key",
    "guidance_delivery_digest",
    "public_entry",
    "verify_keys_value",
]
