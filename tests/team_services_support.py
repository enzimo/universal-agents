"""The team services in process, for gateway tests that run people's commands without NATS.

``InProcessTeamServices`` implements the gateway's ``GatewayTeamServices`` port with the
real handlers (``team_services.process.team_operations``) on the test's database. It
checks each body and reply against the contract's models and makes the frame's retry
key as the registry says, but it does not sign or verify frames: the live tests
(``tests/test_live_team_memory.py``) cover that path over NATS. It stands in only for
what a handler reads from a verified frame: the kind, body, retry key, body digest, the
command token's person and binding, and the sender's roles.
"""

from __future__ import annotations

from datetime import datetime, timezone
from types import SimpleNamespace
from typing import Any, Callable

from runtime_settings.instance_config import GatewayInstanceConfig
from custom_messages.wire.encoding import body_digest
from custom_messages.wire.frame import ReplayKey, VerifiedFrame, body_model, idempotency_key
from custom_messages.wire.kinds import KINDS
from custom_messages.wire.sizes import REPLY_BODY_MAX_BYTES, encoded_size
from custom_transport.protocol1.ids import new_message_id
from team_services.process import team_operations


INSTALLATION = "install_example"


def _now() -> datetime:
    return datetime.now(timezone.utc)


class InProcessTeamServices:
    def __init__(self, config: GatewayInstanceConfig, *, clock: Callable[[], datetime] = _now,
                 sender_roles: frozenset[str] = frozenset({"gateway"})) -> None:
        self.team = config.manager.team_id
        self.handlers: dict[str, Any] = {}
        stand_in_host = SimpleNamespace(live=None, records=None, nc=None, refresh_trust=None)
        for family in team_operations(config, clock, host=stand_in_host):  # type: ignore[arg-type]
            self.handlers.update(family.handlers)
        self.sender_roles = sender_roles
        self.sent: list[tuple[str, dict[str, Any], str]] = []
        self.replies: list[dict[str, Any]] = []

    async def command(self, kind: str, body: dict[str, Any], *, person_ref: str, request_id: str) -> dict[str, Any]:
        verified = stand_in_frame(self.team, kind, body, person_ref=person_ref, request_id=request_id,
                                  sender_roles=self.sender_roles)
        self.sent.append((kind, body, person_ref))
        reply = checked_reply(kind, await self.handlers[kind](verified))
        self.replies.append(reply)
        return reply


def stand_in_frame(team: str, kind: str, body: dict[str, Any], *, person_ref: str | None, request_id: str,
                   sender_roles: frozenset[str] = frozenset({"gateway"}), message_id: str | None = None,
                   binding: str = "command", token_signer: str = "gateway") -> VerifiedFrame:
    """What a handler reads from a verified frame (module docstring); the body is checked first.

    The sender is host ``gateway``; ``token_signer`` names the host that signed the command token.
    """

    typed_body = body_model(kind)[0].validate_python(body)
    msg_id = message_id or new_message_id()
    raw = {"message_id": msg_id, "body": body,
           "audience": {"target": "team_services", "id": team, "team": team}}
    parts = [_pointed(raw, pointer) for pointer in KINDS[kind].idempotency]
    idem = idempotency_key(kind, *parts)
    digest = body_digest(body)
    raw.update(idempotency_key=idem, body_digest=digest)
    return VerifiedFrame(
        frame=SimpleNamespace(  # type: ignore[arg-type]
            kind=kind,
            message_id=msg_id,
            idempotency_key=idem,
            body_digest=digest,
            issuer=SimpleNamespace(runtime="gateway", team=team),
        ),
        body=typed_body,
        raw=raw,
        certificate=SimpleNamespace(roles=sender_roles, installation=INSTALLATION, runtime="gateway"),  # type: ignore[arg-type]
        session=None,
        authority=SimpleNamespace(  # type: ignore[arg-type]
            token=SimpleNamespace(person=person_ref, bound_to=SimpleNamespace(type=binding, id=request_id)),
            certificate=SimpleNamespace(roles=frozenset({"gateway"}), installation=INSTALLATION, runtime=token_signer)),
        replay_key=ReplayKey(installation=INSTALLATION, runtime="gateway", membership_epoch=1, message_id=msg_id),
        frame_digest="0" * 64,
    )


def relayed_frame(team: str, kind: str, body: dict[str, Any], *, person_ref: str,
                  request_id: str = "cmd-relayed") -> VerifiedFrame:
    """A person's command as the team services relay it to an agent's host: sent by the team
    services, carrying the gateway's command token (custom_agents.relayed_task_controls)."""

    frame = stand_in_frame(team, kind, {"request_id": request_id, **body}, person_ref=person_ref,
                           request_id=request_id, sender_roles=frozenset({"team_services"}))
    frame.authority.certificate = SimpleNamespace(roles=frozenset({"gateway"}))  # type: ignore[union-attr,assignment]
    return frame


def checked_reply(kind: str, reply: dict[str, Any]) -> dict[str, Any]:
    """The reply, after checking it against the contract's reply model and the frame's size."""

    body_model(f"{kind}.reply")[0].validate_python(reply)
    size = encoded_size(reply)
    assert size <= REPLY_BODY_MAX_BYTES, f"{kind} reply has {size:,} bytes, more than one reply frame carries"
    return reply


def _pointed(document: dict[str, Any], pointer: str) -> Any:
    value: Any = document
    for step in pointer[1:].split("/"):
        if not isinstance(value, dict) or step not in value:
            return None
        value = value[step]
    return value


def _construct_wire_model(annotation: Any, value: Any) -> Any:
    """Recursively construct typed ``WireModel`` objects from partial test fixture dicts."""

    import types
    import typing
    from custom_messages.wire.models import WireModel

    if isinstance(value, WireModel):
        return value
    origin = typing.get_origin(annotation)
    if origin is typing.Annotated:
        return _construct_wire_model(typing.get_args(annotation)[0], value)
    if origin in (typing.Union, types.UnionType):
        flat_candidates: list[Any] = []
        queue = list(typing.get_args(annotation))
        while queue:
            cand = queue.pop(0)
            if cand is type(None):
                continue
            cand_origin = typing.get_origin(cand)
            if cand_origin is typing.Annotated:
                queue.insert(0, typing.get_args(cand)[0])
            elif cand_origin in (typing.Union, types.UnionType):
                queue = list(typing.get_args(cand)) + queue
            else:
                flat_candidates.append(cand)
        model_candidates: list[type[WireModel]] = []
        for cand in flat_candidates:
            cand_origin = typing.get_origin(cand)
            if isinstance(cand, type) and issubclass(cand, WireModel):
                model_candidates.append(cand)
            elif cand_origin is list and isinstance(value, list):
                elem_type = typing.get_args(cand)[0]
                return [_construct_wire_model(elem_type, item) for item in value]
        if isinstance(value, dict) and model_candidates:
            for cls in model_candidates:
                try:
                    return cls.model_validate(value)
                except Exception:
                    pass
            # Match by Literal discriminator field (type / state / form / target / kind / by)
            for cls in model_candidates:
                matched = False
                for fname, finfo in cls.model_fields.items():
                    if fname in value and typing.get_origin(finfo.annotation) is typing.Literal:
                        if value[fname] in typing.get_args(finfo.annotation):
                            matched = True
                            break
                if matched:
                    return _construct_wire_model(cls, value)
            return _construct_wire_model(model_candidates[0], value)
        return value
    if origin is list and isinstance(value, list):
        elem_type = typing.get_args(annotation)[0]
        return [_construct_wire_model(elem_type, item) for item in value]
    if isinstance(annotation, type) and issubclass(annotation, WireModel) and isinstance(value, dict):
        try:
            return annotation.model_validate(value)
        except Exception:
            from pydantic import MISSING as PYDANTIC_MISSING
            from pydantic_core import PydanticUndefined

            constructed: dict[str, Any] = {}
            for fname, finfo in annotation.model_fields.items():
                if fname in value:
                    constructed[fname] = _construct_wire_model(finfo.annotation, value[fname])
                elif finfo.default is not PydanticUndefined:
                    constructed[fname] = finfo.default
                else:
                    constructed[fname] = PYDANTIC_MISSING
            for k, v in value.items():
                if k not in constructed:
                    constructed[k] = v
            return annotation.model_construct(**constructed)
    return value


def _build_typed_body(kind: str, body: dict[str, Any], *, strict: bool = True) -> Any:
    """Validate ``body`` into its typed ``WireModel`` (or recursively ``model_construct`` for partial test fixtures)."""

    from custom_messages.wire.models import WireModel

    if isinstance(body, WireModel):
        return body
    adapter, _ = body_model(kind)
    if strict:
        return adapter.validate_python(body)
    try:
        return adapter.validate_python(body)
    except Exception:
        factory = getattr(adapter, "_factory", None)
        ann = factory() if callable(factory) else getattr(adapter, "_type", None)
        if ann is not None:
            built = _construct_wire_model(ann, body)
            if isinstance(built, WireModel):
                return built
        if callable(factory):
            return factory().model_construct(**body)
        raise


def make_test_verified_frame(
    kind: str,
    body: dict[str, Any],
    *,
    frame: Any = None,
    certificate: Any = None,
    session: Any = None,
    authority: Any = None,
    raw: dict[str, Any] | None = None,
    replay_key: ReplayKey | None = None,
    frame_digest: str = "0" * 64,
    strict: bool = True,
) -> VerifiedFrame:
    """Build a real ``VerifiedFrame`` with a typed ``WireModel`` body for unit tests."""

    typed_body = _build_typed_body(kind, dict(body), strict=strict)
    raw_doc = dict(raw) if raw is not None else {"kind": kind, "body": dict(body)}
    raw_doc.setdefault("body", dict(body))
    if frame is None:
        frame = SimpleNamespace(
            kind=kind,
            message_id=str(raw_doc.get("message_id") or new_message_id()),
            idempotency_key=str(raw_doc.get("idempotency_key") or f"{kind}:test"),
            body_digest=str(raw_doc.get("body_digest") or body_digest(dict(body))),
            issuer=SimpleNamespace(installation=INSTALLATION, team="team", runtime="test-rt", agent=None),
        )
    else:
        if not hasattr(frame, "kind"):
            frame.kind = kind
        if not hasattr(frame, "idempotency_key") and "idempotency_key" in raw_doc:
            frame.idempotency_key = str(raw_doc["idempotency_key"])
        if not hasattr(frame, "body_digest") and "body_digest" in raw_doc:
            frame.body_digest = str(raw_doc["body_digest"])
    msg_id = str(getattr(frame, "message_id", None) or raw_doc.get("message_id") or new_message_id())
    issuer = getattr(frame, "issuer", None)
    rk = replay_key or ReplayKey(
        installation=str(getattr(issuer, "installation", None) or INSTALLATION),
        runtime=str(getattr(issuer, "runtime", None) or "test-rt"),
        membership_epoch=1,
        message_id=msg_id,
    )
    return VerifiedFrame(
        frame=frame,  # type: ignore[arg-type]
        body=typed_body,
        certificate=certificate,  # type: ignore[arg-type]
        session=session,  # type: ignore[arg-type]
        authority=authority,  # type: ignore[arg-type]
        replay_key=rk,
        frame_digest=frame_digest,
        raw=raw_doc,
    )
