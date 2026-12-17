"""What the registry states about one kind, and dropping unknown fields from a newer minor version."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, NamedTuple, Optional, Protocol, runtime_checkable


@runtime_checkable
class WireValidator(Protocol):
    """Runtime validation interface implemented by generated lazy wire adapters."""

    def validate_python(self, instance: Any, /, **kwargs: Any) -> Any: ...

    def dump_python(self, instance: Any, /, **kwargs: Any) -> Any: ...


def prune(value: Any, shape: Any) -> Any:
    """Keep only what ``shape`` names. Used for frames from a newer minor version, whose
    unknown optional fields are ignored (contracts/messages/v1/README.md, "Versions").
    Anything the shape does not describe is left for strict validation to judge."""

    if shape is None:
        return value
    if "one_of" in shape:
        if isinstance(value, dict):
            variant = shape["variants"].get(str(value.get(shape["one_of"])))
            if variant is not None:
                return prune(value, variant)
        return value
    if "properties" in shape and isinstance(value, dict):
        return {key: prune(item, shape["properties"][key]) for key, item in value.items() if key in shape["properties"]}
    if "items" in shape and isinstance(value, list):
        return [prune(item, shape["items"]) for item in value]
    return value


def protocol_minor(label: str) -> int:
    return int(label.split(".", 1)[1].split("-", 1)[0])


def newer_minor(document: Mapping[str, Any], protocol: str) -> bool:
    """Whether a frame or state record states a newer minor of ``protocol``'s major than ``protocol`` itself.

    Its unknown optional fields are then dropped before strict validation (README, "Versions").
    """

    label = document.get("protocol")
    try:
        return isinstance(label, str) and label.startswith("1.") and protocol_minor(label) > protocol_minor(protocol)
    except ValueError:
        return False


class TokenBinding(NamedTuple):
    """One type of authority token a kind takes (registry ``authority_binding``; README, "On behalf of a person").

    ``type`` is what the token is bound to (``root_task``, ``command`` or
    ``access_request``). ``at`` is the JSON pointer to the body field naming that
    record: the receiver compares the two ids. Without it the handler checks the
    token against the task it holds (``VerifiedAuthority.require_bound_to``).
    ``senders`` are the host roles that may present a token of this type, within
    the senders of the frame's address; None means every sender of that address.
    """

    type: str
    at: Optional[str]
    senders: Optional[tuple[str, ...]]


@dataclass(frozen=True)
class KindSpec:
    name: str
    delivery_class: str
    # Audience target -> the address that delivers to it: the kind's own addresses
    # and its copies (registry copy_to). Each address delivers to one target.
    addresses: dict[str, str]
    # The audience targets that get a copy of each frame (README, "Durable copies").
    copies: tuple[str, ...]
    # JSON pointers into the frame whose values make the idempotency key.
    idempotency: tuple[str, ...]
    body_model: WireValidator
    reply_model: Optional[WireValidator]
    reply_errors: tuple[str, ...]
    senders: tuple[str, ...]
    # Audience target -> the fewer roles that may publish to that address (registry
    # senders_by_address); other targets take ``senders``.
    senders_by_target: dict[str, tuple[str, ...]]
    receivers: tuple[str, ...]
    expiry_seconds: int
    authority: str
    # Audience target -> a narrower authority for that address (registry
    # authority_by_address); other targets take ``authority``.
    authority_by_target: dict[str, str]
    # The token types this kind takes, one binding per type; empty when it takes no
    # token. A token of any other type is refused.
    authority_binding: tuple[TokenBinding, ...]
    # What the schema cannot say, checked after it (README, "What bodies carry").
    body_rules: tuple[dict[str, Any], ...]
    execution_slot: bool
    accepted_while_paused: bool
    priority: str
    routing: str
    # The edges an agent may send it on (team-topologies.yaml), or ("none",).
    topology_edges: tuple[str, ...]
    ledger: str
    wakes_model: Any
    rendering: str
    body_shape: Any
    reply_shape: Any
    # standard, or proof_of_possession: signed by the key the body presents (a join).
    verification: str = "standard"

    def prune(self, body: Any) -> Any:
        return prune(body, self.body_shape)


@dataclass(frozen=True)
class StateSpec:
    """A signed key-value record: its bucket and key form, who signs and stores it, and its body model."""

    name: str
    bucket: str
    key: str
    signer: str
    signer_roles: tuple[str, ...]
    writers: tuple[str, ...]
    # The bucket's per-key lifetime (registry ttl_seconds): a record of this kind must
    # expire within it, so an old copy is never read as current. None when records last.
    ttl_seconds: Optional[int]
    # How long after it is written a record may end (registry max_lifetime_seconds). For a
    # trust record it bounds when a receiver forgets it (never the revocations record, which
    # a newer one replaces). None for records without a longest lifetime.
    max_lifetime_seconds: Optional[int]
    # How long after it is written a record still counts as fresh for readers that need a
    # recent one (registry fresh_seconds; the block list's fresh_check tools). None when no
    # reader judges the record by its age.
    fresh_seconds: Optional[int]
    body_model: WireValidator
    # What a newer minor's record body may hold that this version knows (see prune).
    body_shape: Any

    def bucket_for(self, team: str) -> str:
        """The bucket that holds this record of ``team``: a bucket per team names it, any other is shared."""

        return self.bucket.replace("{team}", team)
