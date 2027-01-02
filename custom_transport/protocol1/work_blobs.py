"""Shared protocol 1 ``UA1_BLOBS`` codecs and verified helpers for gateway/agent work.

Covers plan 13C.6 ("Blob references", question 8) and acceptance criterion A5:

- Attachments of person requests (``task.request.body.attachments``) and question
  answers (``task.answer.body.attachments``).
- Oversized root requests (``task.request.body.work.root_request``) when the person's
  instructions or replied message exceed ``INLINE_TEXT_MAX_CHARS`` (32,768).
- Oversized answers on ``task.answer.body.text_file`` and
  ``task.result.body.outcome.answer`` (``form: "file"``).
- Files carried by results (``task.result.body.outcome.artifacts``) and notices
  (``person.notify.body.attachments``).
- Non-secret credential template candidates (``credential.form.request.body.template_variant.template``).

Every downloaded blob is checked against ``max_bytes``, exact declared ``size``, and
exact SHA-256 digest before returning bytes; any mismatch raises ``BlobCorrupted``.
"""

from __future__ import annotations

import hmac
import json
import re
from dataclasses import dataclass
from typing import Any, Mapping, Optional, Sequence

from custom_messages.contracts.attachments_v1 import (
    AttachmentKind,
    AttachmentStorageRef,
    UserTaskAttachment,
)
from custom_messages.contracts.conversation_reference_v1 import (
    ConversationReferenceV1,
    ConversationReferenceValidationError,
    decode_referenced_conversations,
    encode_referenced_conversations,
    parse_referenced_conversations,
)
from custom_messages.contracts.knowledge_view_v1 import (
    KnowledgeView,
    KnowledgeViewValidationError,
    decode_knowledge_view,
    encode_knowledge_view,
)
from custom_messages.contracts.replied_message_v1 import (
    RepliedMessage,
    encode_replied_message,
)
from custom_messages.wire.encoding import b64url, b64url_decode
from custom_messages.wire.sizes import INLINE_TEXT_MAX_CHARS
from custom_transport.protocol1.blob_errors import (
    MAX_TASK_ATTACHMENT_BYTES,
    canonical_sha256_b64url,
)
from custom_transport.protocol1.blobs import (
    BlobCorrupted,
    BlobOwner,
    BlobTooLarge,
    sha256_unpadded,
    validate_sha256,
)
from custom_transport.protocol1.knowledge_blobs import BlobStore

TEXT_PLAIN_MEDIA_TYPE = "text/plain"
APPLICATION_JSON_MEDIA_TYPE = "application/json"
DEFAULT_MEDIA_TYPE = "application/octet-stream"

MAX_ROOT_REQUEST_BLOB_BYTES = 4 * 1024 * 1024
MAX_CHECKPOINT_BLOB_BYTES = 4 * 1024 * 1024
MAX_ANSWER_TEXT_BLOB_BYTES = 4 * 1024 * 1024
MAX_TEMPLATE_VARIANT_BLOB_BYTES = 256 * 1024
MAX_TEMPLATE_VARIANT_JSON_DEPTH = 32
MAX_OUTGOING_BLOB_BYTES = 256 * 1024 * 1024
_TEMPLATE_VARIANT_SECRET_KINDS = frozenset(
    {"password", "token", "api_key", "secret", "totp", "credential_file"}
)
# Conservative serialized JSON UTF-8 byte budget for inline text + replied_message + attachments
# so signed frames stay comfortably within MAX_FRAME_BYTES (262,144) even for 4-byte UTF-8 or
# JSON-escaped characters (F27 / DI-7).
INLINE_ROOT_REQUEST_MAX_JSON_BYTES = 180_000
INLINE_ANSWER_MAX_JSON_BYTES = 180_000
OFFLOADED_PREVIEW_MAX_UTF8_BYTES = 4_096

_HEX_SHA256_PATTERN = re.compile(r"^[0-9a-fA-F]{64}$")
_MEDIA_TYPE_PATTERN = re.compile(
    r"^[a-z0-9][a-z0-9!#$&^_.+-]{0,63}/[a-z0-9][a-z0-9!#$&^_.+-]{0,63}$"
)
_VALID_ATTACHMENT_KINDS = frozenset({"image", "document", "audio", "video", "other"})
_VALID_NOTIFY_KINDS = frozenset({"auto", "image", "document", "audio", "video"})

_ROOT_REQUEST_PREVIEW_SUFFIX = "\n\n[Full request stored in work.root_request blob]"


def sha256_b64url_from_hex(hex_digest: str) -> str:
    """Convert a 64-character hex SHA-256 digest into canonical unpadded base64url (43 chars)."""

    cleaned = str(hex_digest or "").strip()
    if not _HEX_SHA256_PATTERN.fullmatch(cleaned):
        raise ValueError(f"invalid hex sha256 digest: {hex_digest!r}")
    return b64url(bytes.fromhex(cleaned))


def sha256_hex_from_b64url(b64_digest: str) -> str:
    """Convert a canonical unpadded base64url SHA-256 digest into 64-char lowercase hex."""

    validated = validate_sha256(b64_digest)
    return b64url_decode(validated).hex()


def normalize_sha256_for_vouch(digest: str) -> str:
    """Normalize real SHA-256 digests (hex or base64url) to unpadded base64url; keep synthetic test strings."""

    cleaned = str(digest or "").strip()
    if not cleaned:
        return ""
    try:
        return canonical_sha256_b64url(cleaned)
    except ValueError:
        return cleaned


def validate_protocol1_media_type(content_type: Optional[str]) -> str:
    """Normalize a MIME content type to satisfy ``common.schema.json#/$defs/blob_ref/media_type``."""

    raw = str(content_type or "").split(";", 1)[0].strip().lower()
    if raw and _MEDIA_TYPE_PATTERN.fullmatch(raw):
        return raw
    return DEFAULT_MEDIA_TYPE


def normalize_blob_name(name: Optional[str], *, fallback: str = "attachment") -> str:
    cleaned = str(name or "").strip() or fallback
    return cleaned[:255]


def normalize_attachment_kind(kind: Optional[str]) -> AttachmentKind:
    cleaned = str(kind or "other").strip().lower()
    if cleaned in _VALID_ATTACHMENT_KINDS:
        return cleaned  # type: ignore[return-value]
    return "other"


def normalize_notify_kind(kind: Optional[str]) -> str:
    cleaned = str(kind or "auto").strip().lower()
    if cleaned in _VALID_NOTIFY_KINDS:
        return cleaned
    return "document"


def _clean_nonempty(value: Any) -> Optional[str]:
    if isinstance(value, str) and value.strip():
        return value.strip()
    return None


def _schedule_run_owner_fields(schedule_run: Any) -> tuple[Optional[str], Optional[str]]:
    """Extract ``(request_id, person_ref)`` from a ``ScheduleRunIdentityV1`` or mapping."""

    if schedule_run is None:
        return None, None
    if isinstance(schedule_run, Mapping):
        permit = schedule_run.get("permit")
        context_id = _clean_nonempty(schedule_run.get("context_id"))
    else:
        permit = getattr(schedule_run, "permit", None)
        context_id = _clean_nonempty(getattr(schedule_run, "context_id", None))
    if isinstance(permit, Mapping):
        person_ref = _clean_nonempty(permit.get("person"))
    elif permit is not None:
        person_ref = _clean_nonempty(getattr(permit, "person", None))
    else:
        person_ref = None
    return context_id, person_ref


def blob_owner_from_authority(
    authority: Any,
    *,
    schedule_run: Any = None,
    fallback_agent_id: Optional[str] = None,
) -> BlobOwner:
    """Derive a ``BlobOwner`` from a root-task authority token or scheduled-run identity, else ``fallback_agent_id``."""

    person_ref: Optional[str] = None
    request_id: Optional[str] = None
    if isinstance(authority, Mapping):
        person_ref = _clean_nonempty(authority.get("person"))
        bound = authority.get("bound_to")
        if isinstance(bound, Mapping) and bound.get("type") == "root_task":
            request_id = _clean_nonempty(bound.get("request_id"))
    elif authority is not None:
        person_ref = _clean_nonempty(getattr(authority, "person", None))
        bound = getattr(authority, "bound_to", None)
        if getattr(bound, "type", None) == "root_task":
            request_id = _clean_nonempty(getattr(bound, "request_id", None))

    if request_id and person_ref:
        return BlobOwner(request_id=request_id, person_ref=person_ref)

    sched_request_id, sched_person_ref = _schedule_run_owner_fields(schedule_run)
    if sched_request_id and sched_person_ref:
        return BlobOwner(request_id=sched_request_id, person_ref=sched_person_ref)

    if fallback_agent_id and str(fallback_agent_id).strip():
        return BlobOwner(agent_id=str(fallback_agent_id).strip())
    raise ValueError("Cannot build BlobOwner without either (request_id, person_ref) or agent_id.")


async def fetch_verified_blob(
    blobs: BlobStore,
    ref: Mapping[str, Any],
    *,
    max_bytes: int,
    expected_media_type: Optional[str] = None,
) -> bytes:
    """Fetch a ``UA1_BLOBS`` object and verify size bounds, exact size, media type, and SHA-256 digest."""

    if not isinstance(ref, Mapping):
        raise BlobCorrupted("Blob reference must be a mapping.")
    raw_sha = ref.get("sha256")
    if not isinstance(raw_sha, str):
        raise BlobCorrupted("Blob reference is missing sha256.")
    try:
        expected_sha = validate_sha256(raw_sha)
    except ValueError as exc:
        raise BlobCorrupted(f"Blob reference has invalid sha256: {exc}") from exc

    raw_size = ref.get("size")
    if not isinstance(raw_size, int) or isinstance(raw_size, bool) or raw_size < 0:
        raise BlobCorrupted(f"Blob reference has invalid size: {raw_size!r}")
    if raw_size > max_bytes:
        raise BlobTooLarge(
            f"Blob size {raw_size:,} bytes exceeds the maximum allowed {max_bytes:,} bytes."
        )

    media_type = str(ref.get("media_type") or "")
    if expected_media_type is not None and media_type != expected_media_type:
        raise BlobCorrupted(
            f"Blob media_type {media_type!r} does not match expected {expected_media_type!r}."
        )

    data = bytes(await blobs.get(ref, max_bytes=max_bytes))
    if len(data) > max_bytes:
        raise BlobTooLarge(
            f"Downloaded blob size {len(data):,} bytes exceeds the maximum allowed {max_bytes:,} bytes."
        )
    if len(data) != raw_size:
        raise BlobCorrupted(
            f"Downloaded blob size {len(data)} bytes does not match declared size {raw_size}."
        )
    actual_sha = sha256_unpadded(data)
    if not hmac.compare_digest(actual_sha, expected_sha):
        raise BlobCorrupted(
            f"Downloaded blob SHA-256 digest mismatch (expected {expected_sha}, got {actual_sha})."
        )
    return data


def _json_utf8_bytes(value: Any) -> int:
    return len(json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))


@dataclass(frozen=True)
class EncodedRootRequest:
    """Result of encoding a root request inline or offloading it to ``work.root_request``."""

    instructions: str
    replied_message: Optional[RepliedMessage]
    knowledge_view: Optional[KnowledgeView]
    root_request_blob: Optional[dict[str, Any]]
    referenced_conversations: tuple[ConversationReferenceV1, ...] = ()


@dataclass(frozen=True)
class RootRequestBlobPayload:
    """Verified payload restored from a ``work.root_request`` blob in ``UA1_BLOBS``."""

    instructions: str
    replied_message: Optional[dict[str, Any]]
    knowledge_view: Optional[dict[str, Any]] = None
    referenced_conversations: Optional[list[dict[str, Any]]] = None


def needs_root_request_blob(
    instructions: str,
    replied_message: Optional[RepliedMessage] = None,
    *,
    attachments: Sequence[Mapping[str, Any]] = (),
    knowledge_view: Optional[KnowledgeView] = None,
    referenced_conversations: Sequence[ConversationReferenceV1 | Mapping[str, Any]] = (),
) -> bool:
    """Whether a root request must offload to ``work.root_request`` (char limit or UTF-8 byte budget, F27)."""

    if len(instructions) > INLINE_TEXT_MAX_CHARS:
        return True
    total_bytes = _json_utf8_bytes(instructions)
    encoded_replied = encode_replied_message(replied_message)
    if encoded_replied is not None:
        total_bytes += _json_utf8_bytes(encoded_replied)
    encoded_view = encode_knowledge_view(knowledge_view)
    if encoded_view is not None:
        total_bytes += _json_utf8_bytes(encoded_view)
    encoded_refs = encode_referenced_conversations(referenced_conversations)
    if encoded_refs:
        total_bytes += _json_utf8_bytes(encoded_refs)
    if attachments:
        total_bytes += _json_utf8_bytes(list(attachments))
    return total_bytes > INLINE_ROOT_REQUEST_MAX_JSON_BYTES


def needs_answer_text_blob(
    text: Optional[str],
    *,
    replied_message: Optional[RepliedMessage] = None,
    attachments: Sequence[Mapping[str, Any]] = (),
    knowledge_view: Optional[KnowledgeView] = None,
    referenced_conversations: Sequence[ConversationReferenceV1 | Mapping[str, Any]] = (),
) -> bool:
    """Whether a ``task.answer`` body text must offload to ``text_file`` (char limit or UTF-8 byte budget, F27)."""

    if not text:
        return False
    if len(text) > INLINE_TEXT_MAX_CHARS:
        return True
    total_bytes = _json_utf8_bytes(text)
    encoded_replied = encode_replied_message(replied_message)
    if encoded_replied is not None:
        total_bytes += _json_utf8_bytes(encoded_replied)
    encoded_view = encode_knowledge_view(knowledge_view)
    if encoded_view is not None:
        total_bytes += _json_utf8_bytes(encoded_view)
    encoded_refs = encode_referenced_conversations(referenced_conversations)
    if encoded_refs:
        total_bytes += _json_utf8_bytes(encoded_refs)
    if attachments:
        total_bytes += _json_utf8_bytes(list(attachments))
    return total_bytes > INLINE_ANSWER_MAX_JSON_BYTES


def _truncate_utf8_with_suffix(
    text: str,
    *,
    max_chars: int,
    max_bytes: int,
    suffix: str,
) -> str:
    """Truncate ``text`` cleanly on Unicode code points so ``len <= max_chars`` and JSON UTF-8 bytes <= ``max_bytes``."""

    if len(text) <= max_chars and _json_utf8_bytes(text) <= max_bytes:
        return text
    char_budget = max(1, max_chars - len(suffix))
    candidate = text[:char_budget]
    suffix_bytes = _json_utf8_bytes(suffix)
    byte_budget = max(32, max_bytes - suffix_bytes)
    if _json_utf8_bytes(candidate) <= byte_budget:
        return candidate + suffix
    # Binary search largest character prefix whose JSON-encoded UTF-8 fits in byte_budget.
    lo, hi = 1, len(candidate)
    best = 1
    while lo <= hi:
        mid = (lo + hi) // 2
        if _json_utf8_bytes(candidate[:mid]) <= byte_budget:
            best = mid
            lo = mid + 1
        else:
            hi = mid - 1
    return candidate[:best] + suffix


async def store_root_request_blob(
    blobs: Optional[BlobStore],
    *,
    owner: BlobOwner,
    instructions: str,
    replied_message: Optional[RepliedMessage] = None,
    knowledge_view: Optional[KnowledgeView] = None,
    referenced_conversations: Sequence[ConversationReferenceV1 | Mapping[str, Any]] = (),
) -> dict[str, Any]:
    """Store ``root_request.json`` in ``UA1_BLOBS`` and return its verified ``blob_ref`` (11A.5, C21)."""

    if blobs is None:
        raise RuntimeError(
            "Storing work.root_request requires UA1_BLOBS, which is not configured on this host."
        )
    blob_payload: dict[str, Any] = {
        "instructions": instructions,
        "replied_message": encode_replied_message(replied_message),
    }
    encoded_view = encode_knowledge_view(knowledge_view)
    if encoded_view is not None:
        blob_payload["knowledge_view"] = encoded_view
    encoded_refs = encode_referenced_conversations(referenced_conversations)
    if encoded_refs:
        blob_payload["referenced_conversations"] = encoded_refs
    encoded_bytes = json.dumps(blob_payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    if len(encoded_bytes) > MAX_ROOT_REQUEST_BLOB_BYTES:
        raise BlobTooLarge(
            f"Root request payload ({len(encoded_bytes):,} bytes) exceeds {MAX_ROOT_REQUEST_BLOB_BYTES:,} bytes."
        )
    ref = await blobs.put(
        encoded_bytes,
        media_type=APPLICATION_JSON_MEDIA_TYPE,
        owner=owner,
        name="root_request.json",
    )
    return dict(ref)


async def encode_root_request_text(
    blobs: Optional[BlobStore],
    *,
    owner: BlobOwner,
    instructions: str,
    replied_message: Optional[RepliedMessage] = None,
    knowledge_view: Optional[KnowledgeView] = None,
    referenced_conversations: Sequence[ConversationReferenceV1 | Mapping[str, Any]] = (),
    attachments: Sequence[Mapping[str, Any]] = (),
) -> EncodedRootRequest:
    """Keep root request inline when within char & UTF-8 byte budgets, else store full payload in ``UA1_BLOBS`` (F27)."""

    parsed_refs = parse_referenced_conversations(referenced_conversations)
    if not needs_root_request_blob(
        instructions,
        replied_message,
        attachments=attachments,
        knowledge_view=knowledge_view,
        referenced_conversations=parsed_refs,
    ):
        return EncodedRootRequest(
            instructions=instructions,
            replied_message=replied_message,
            knowledge_view=knowledge_view,
            root_request_blob=None,
            referenced_conversations=parsed_refs,
        )
    ref = await store_root_request_blob(
        blobs,
        owner=owner,
        instructions=instructions,
        replied_message=replied_message,
        knowledge_view=knowledge_view,
        referenced_conversations=parsed_refs,
    )
    inline_instructions = _truncate_utf8_with_suffix(
        instructions,
        max_chars=min(INLINE_TEXT_MAX_CHARS, OFFLOADED_PREVIEW_MAX_UTF8_BYTES),
        max_bytes=OFFLOADED_PREVIEW_MAX_UTF8_BYTES,
        suffix=_ROOT_REQUEST_PREVIEW_SUFFIX,
    )
    # Full replied_message, knowledge_view, and referenced_conversations are stored in root_request.json
    # and restored on decode; omit inline copies so large multi-byte payloads never push the signed frame
    # past MAX_FRAME_BYTES.
    return EncodedRootRequest(
        instructions=inline_instructions,
        replied_message=None,
        knowledge_view=None,
        root_request_blob=ref,
        referenced_conversations=(),
    )


def _decode_blob_knowledge_view(raw_view: Any) -> Optional[dict[str, Any]]:
    if raw_view is None:
        return None
    if not isinstance(raw_view, Mapping):
        raise BlobCorrupted("work.root_request blob knowledge_view must be an object or null.")
    try:
        return encode_knowledge_view(decode_knowledge_view(raw_view))
    except KnowledgeViewValidationError as exc:
        raise BlobCorrupted(f"work.root_request blob knowledge_view is invalid: {exc}") from exc


def _decode_blob_referenced_conversations(raw_refs: Any) -> Optional[list[dict[str, Any]]]:
    if raw_refs is None:
        return None
    if not isinstance(raw_refs, list):
        raise BlobCorrupted("work.root_request blob referenced_conversations must be a list or null.")
    try:
        decoded = decode_referenced_conversations(raw_refs)
    except ConversationReferenceValidationError as exc:
        raise BlobCorrupted(f"work.root_request blob referenced_conversations is invalid: {exc}") from exc
    return encode_referenced_conversations(decoded) or None


async def decode_root_request_blob(
    blobs: BlobStore,
    ref: Mapping[str, Any],
) -> RootRequestBlobPayload:
    """Fetch, verify, and decode ``work.root_request`` back to ``RootRequestBlobPayload``."""

    raw = await fetch_verified_blob(
        blobs,
        ref,
        max_bytes=MAX_ROOT_REQUEST_BLOB_BYTES,
        expected_media_type=APPLICATION_JSON_MEDIA_TYPE,
    )
    try:
        parsed = json.loads(raw.decode("utf-8"))
    except (ValueError, RecursionError) as exc:
        # Also an integer of more than 4,300 digits (a plain ValueError) and deep nesting
        # (RecursionError): receivers refuse a task for a corrupt blob and treat any other
        # error as their own failure.
        raise BlobCorrupted("work.root_request blob is not valid UTF-8 JSON.") from exc
    if not isinstance(parsed, Mapping):
        raise BlobCorrupted("work.root_request blob JSON must be an object.")
    instructions = parsed.get("instructions")
    if not isinstance(instructions, str) or not instructions:
        raise BlobCorrupted("work.root_request blob JSON is missing non-empty instructions.")
    replied = parsed.get("replied_message")
    if replied is not None and not isinstance(replied, Mapping):
        raise BlobCorrupted("work.root_request blob replied_message must be an object or null.")
    knowledge_view = _decode_blob_knowledge_view(parsed.get("knowledge_view"))
    referenced_conversations = _decode_blob_referenced_conversations(parsed.get("referenced_conversations"))
    return RootRequestBlobPayload(
        instructions=instructions,
        replied_message=(dict(replied) if isinstance(replied, Mapping) else None),
        knowledge_view=knowledge_view,
        referenced_conversations=referenced_conversations,
    )


async def encode_long_text_blob(
    blobs: Optional[BlobStore],
    text: str,
    *,
    owner: BlobOwner,
    name: str = "answer.txt",
) -> dict[str, Any]:
    """Store oversized UTF-8 text (> 32,768 chars) as a ``text/plain`` blob in ``UA1_BLOBS``."""

    if blobs is None:
        raise RuntimeError(
            "Oversized text requires UA1_BLOBS, which is not configured on this host."
        )
    data = text.encode("utf-8")
    if len(data) > MAX_ANSWER_TEXT_BLOB_BYTES:
        raise BlobTooLarge(
            f"Text blob ({len(data):,} bytes) exceeds maximum allowed {MAX_ANSWER_TEXT_BLOB_BYTES:,} bytes."
        )
    ref = await blobs.put(
        data,
        media_type=TEXT_PLAIN_MEDIA_TYPE,
        owner=owner,
        name=normalize_blob_name(name, fallback="answer.txt"),
    )
    return dict(ref)


async def decode_long_text_blob(
    blobs: BlobStore,
    ref: Mapping[str, Any],
    *,
    max_bytes: int = MAX_ANSWER_TEXT_BLOB_BYTES,
) -> str:
    """Fetch, digest-verify, and decode a ``text/plain`` blob from ``UA1_BLOBS``."""

    raw = await fetch_verified_blob(
        blobs,
        ref,
        max_bytes=max_bytes,
        expected_media_type=TEXT_PLAIN_MEDIA_TYPE,
    )
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise BlobCorrupted("Text blob is not valid UTF-8.") from exc


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"Non-standard JSON constant {token!r} is not allowed in template_variant.")


def _check_json_text_depth(raw_text: str, *, max_depth: int = MAX_TEMPLATE_VARIANT_JSON_DEPTH) -> None:
    """Enforce bounded JSON nesting depth iteratively before ``json.loads`` allocates containers."""

    depth = 0
    in_string = False
    escaped = False
    for ch in raw_text:
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch in "{[":
            depth += 1
            if depth > max_depth:
                raise ValueError(
                    f"template_variant JSON nesting depth exceeds maximum allowed {max_depth}."
                )
        elif ch in "}]":
            if depth > 0:
                depth -= 1


def _check_json_object_depth(value: Any, *, max_depth: int = MAX_TEMPLATE_VARIANT_JSON_DEPTH) -> None:
    """Enforce bounded container nesting depth iteratively before ``json.dumps``."""

    stack: list[tuple[Any, int]] = [(value, 1)]
    while stack:
        current, depth = stack.pop()
        if depth > max_depth:
            raise ValueError(
                f"template_variant JSON nesting depth exceeds maximum allowed {max_depth}."
            )
        if isinstance(current, Mapping):
            next_depth = depth + 1
            for item in current.values():
                if isinstance(item, (Mapping, list, tuple)):
                    stack.append((item, next_depth))
        elif isinstance(current, (list, tuple)):
            next_depth = depth + 1
            for item in current:
                if isinstance(item, (Mapping, list, tuple)):
                    stack.append((item, next_depth))


def _reject_template_variant_secret_field(field: Mapping[str, Any], *, fallback_name: Any = None) -> None:
    raw_value = field.get("value")
    if raw_value is None or not str(raw_value).strip():
        return
    visibility = str(field.get("visibility") or "").strip().lower()
    kind = str(field.get("kind") or "").strip().lower()
    explicitly_visible = (
        visibility == "metadata_visible"
        and kind not in _TEMPLATE_VARIANT_SECRET_KINDS
        and not bool(field.get("secret", False))
    )
    if not explicitly_visible:
        label = field.get("name") or field.get("field_ref") or fallback_name or "<unnamed>"
        raise ValueError(f"Template variant secret or unclassified field {label!r} must not include a value.")


def _reject_template_variant_secret_values(template: Mapping[str, Any]) -> None:
    """Reject secret or non-explicitly-visible field values inside ``template_variant.template``."""

    stack: list[Any] = [template]
    while stack:
        current = stack.pop()
        if isinstance(current, Mapping):
            fields = current.get("fields")
            if isinstance(fields, (list, tuple)):
                for entry in fields:
                    if isinstance(entry, Mapping):
                        _reject_template_variant_secret_field(entry)
                    elif isinstance(entry, (list, tuple)):
                        stack.append(entry)
            elif isinstance(fields, Mapping):
                for name, entry in fields.items():
                    if isinstance(entry, Mapping):
                        _reject_template_variant_secret_field(entry, fallback_name=name)
                    elif isinstance(entry, (list, tuple)):
                        stack.append(entry)
            for key, value in current.items():
                if key == "fields":
                    continue
                if isinstance(value, (Mapping, list, tuple)):
                    stack.append(value)
        elif isinstance(current, (list, tuple)):
            for item in current:
                if isinstance(item, (Mapping, list, tuple)):
                    stack.append(item)


async def encode_template_variant_blob(
    blobs: Optional[BlobStore],
    template: Mapping[str, Any],
    *,
    owner: BlobOwner,
    name: str = "template_variant.json",
) -> dict[str, Any]:
    """Store a non-secret credential template candidate JSON object in ``UA1_BLOBS``."""

    if not isinstance(template, Mapping):
        raise ValueError("Template variant payload must be a JSON object.")
    _check_json_object_depth(template)
    _reject_template_variant_secret_values(template)
    if blobs is None:
        raise RuntimeError(
            "Credential template variants require UA1_BLOBS, which is not configured on this host."
        )
    encoded_bytes = json.dumps(
        dict(template),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")
    if len(encoded_bytes) > MAX_TEMPLATE_VARIANT_BLOB_BYTES:
        raise BlobTooLarge(
            f"Template variant JSON ({len(encoded_bytes):,} bytes) exceeds maximum allowed "
            f"{MAX_TEMPLATE_VARIANT_BLOB_BYTES:,} bytes."
        )
    ref = await blobs.put(
        encoded_bytes,
        media_type=APPLICATION_JSON_MEDIA_TYPE,
        owner=owner,
        name=normalize_blob_name(name, fallback="template_variant.json"),
    )
    payload: dict[str, Any] = {
        "sha256": validate_sha256(str(ref["sha256"])),
        "size": int(ref["size"]),
        "media_type": APPLICATION_JSON_MEDIA_TYPE,
    }
    raw_name = ref.get("name")
    if isinstance(raw_name, str) and raw_name.strip():
        payload["name"] = normalize_blob_name(raw_name, fallback="template_variant.json")
    return payload


async def decode_template_variant_blob(
    blobs: BlobStore,
    ref: Mapping[str, Any],
    *,
    max_bytes: int = MAX_TEMPLATE_VARIANT_BLOB_BYTES,
) -> dict[str, Any]:
    """Fetch, digest-verify, and decode a ``template_variant.template`` JSON object from ``UA1_BLOBS``."""

    raw = await fetch_verified_blob(
        blobs,
        ref,
        max_bytes=max_bytes,
        expected_media_type=APPLICATION_JSON_MEDIA_TYPE,
    )
    try:
        raw_text = raw.decode("utf-8")
        _check_json_text_depth(raw_text)
        parsed = json.loads(raw_text, parse_constant=_reject_json_constant)
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
        raise BlobCorrupted(f"template_variant blob failed strict JSON validation: {exc}") from exc
    if not isinstance(parsed, dict):
        raise BlobCorrupted("template_variant blob JSON must be an object.")
    try:
        _check_json_object_depth(parsed)
        _reject_template_variant_secret_values(parsed)
    except ValueError as exc:
        raise BlobCorrupted(str(exc)) from exc
    return parsed


def attachment_to_blob_task_attachment(attachment: UserTaskAttachment) -> UserTaskAttachment:
    """Build the canonical blob-backed ``UserTaskAttachment`` matching protocol 1 wire decode.

    Used by the gateway before computing ``request_context_id`` / ``answer_context_id`` so the
    vouched attachment digest matches what the agent reconstructs from the protocol 1 wire
    ``attachment`` object (no local filesystem paths).
    """

    media_type = validate_protocol1_media_type(attachment.content_type)
    filename = normalize_blob_name(attachment.filename, fallback=attachment.attachment_id)
    b64_sha = canonical_sha256_b64url(attachment.sha256)
    hex_sha = sha256_hex_from_b64url(b64_sha)
    caption = (
        str(attachment.caption).strip()[:1000]
        if attachment.caption and str(attachment.caption).strip()
        else None
    )
    return attachment.model_copy(
        update={
            "filename": filename,
            "content_type": media_type,
            "kind": normalize_attachment_kind(attachment.kind),
            "sha256": hex_sha,
            "caption": caption,
            "storage_refs": [
                AttachmentStorageRef(
                    storage_type="blob",
                    sha256=b64_sha,
                    size=int(attachment.size_bytes),
                    media_type=media_type,
                    name=filename,
                )
            ],
        }
    )


def encode_protocol1_attachment(
    attachment: UserTaskAttachment,
    blob_ref: Mapping[str, Any],
) -> dict[str, Any]:
    """Encode one ``UserTaskAttachment`` + uploaded ``blob_ref`` to ``common.schema.json#/$defs/attachment``."""

    media_type = validate_protocol1_media_type(str(blob_ref.get("media_type") or attachment.content_type))
    name = normalize_blob_name(str(blob_ref.get("name") or attachment.filename), fallback=attachment.attachment_id)
    ref_payload: dict[str, Any] = {
        "sha256": validate_sha256(str(blob_ref["sha256"])),
        "size": int(blob_ref["size"]),
        "media_type": media_type,
        "name": name,
    }
    encoded: dict[str, Any] = {
        "attachment_id": attachment.attachment_id,
        "blob": ref_payload,
        "kind": normalize_attachment_kind(attachment.kind),
    }
    if attachment.caption and str(attachment.caption).strip():
        encoded["caption"] = str(attachment.caption).strip()[:1000]
    return encoded


def decode_protocol1_attachment(raw: Mapping[str, Any]) -> UserTaskAttachment:
    """Decode one protocol 1 ``common.schema.json#/$defs/attachment`` dict into a blob-backed ``UserTaskAttachment``."""

    if not isinstance(raw, Mapping):
        raise ValueError("Protocol 1 attachment must be a mapping.")
    attachment_id = str(raw.get("attachment_id") or "").strip()
    blob = raw.get("blob")
    if not attachment_id or not isinstance(blob, Mapping):
        raise ValueError("Protocol 1 attachment requires attachment_id and blob.")
    b64_sha = validate_sha256(str(blob.get("sha256") or ""))
    raw_size = blob.get("size")
    if not isinstance(raw_size, int) or isinstance(raw_size, bool) or raw_size < 0:
        raise ValueError(f"Protocol 1 attachment blob has invalid size: {raw_size!r}")
    media_type = validate_protocol1_media_type(str(blob.get("media_type") or ""))
    filename = normalize_blob_name(
        str(blob.get("name") or "") if blob.get("name") else None,
        fallback=attachment_id,
    )
    kind = normalize_attachment_kind(str(raw.get("kind") or "other"))
    raw_caption = raw.get("caption")
    caption = str(raw_caption).strip()[:1000] if isinstance(raw_caption, str) and raw_caption.strip() else None
    return UserTaskAttachment(
        attachment_id=attachment_id,
        filename=filename,
        content_type=media_type,
        kind=kind,
        size_bytes=raw_size,
        sha256=sha256_hex_from_b64url(b64_sha),
        origin="other",
        storage_refs=[
            AttachmentStorageRef(
                storage_type="blob",
                sha256=b64_sha,
                size=raw_size,
                media_type=media_type,
                name=filename,
            )
        ],
        caption=caption,
    )


def decode_protocol1_attachments(raw_items: Any) -> list[UserTaskAttachment]:
    """Decode a sequence of protocol 1 ``attachment`` dicts into ``UserTaskAttachment`` records."""

    if not isinstance(raw_items, Sequence) or isinstance(raw_items, (str, bytes)):
        return []
    return [decode_protocol1_attachment(item) for item in raw_items if isinstance(item, Mapping)]


def encode_protocol1_notify_attachment(
    blob_ref: Mapping[str, Any],
    *,
    kind: Optional[str] = "auto",
    caption: Optional[str] = None,
) -> dict[str, Any]:
    """Encode one uploaded ``blob_ref`` into a ``person.notify.body.attachments`` item."""

    media_type = validate_protocol1_media_type(str(blob_ref.get("media_type") or ""))
    ref_payload: dict[str, Any] = {
        "sha256": validate_sha256(str(blob_ref["sha256"])),
        "size": int(blob_ref["size"]),
        "media_type": media_type,
    }
    raw_name = blob_ref.get("name")
    if isinstance(raw_name, str) and raw_name.strip():
        ref_payload["name"] = normalize_blob_name(raw_name)
    item: dict[str, Any] = {
        "blob": ref_payload,
        "kind": normalize_notify_kind(kind),
    }
    if caption and str(caption).strip():
        item["caption"] = str(caption).strip()[:1000]
    return item


async def store_checkpoint_blob(
    blobs: Optional[BlobStore],
    *,
    owner: BlobOwner,
    payload: Mapping[str, Any],
    name: str = "checkpoint.json",
) -> dict[str, Any]:
    """Store a running task checkpoint JSON payload in ``UA1_BLOBS`` and return its verified ``blob_ref`` (11A.10)."""

    if blobs is None:
        raise RuntimeError(
            "Storing a task checkpoint requires UA1_BLOBS, which is not configured on this host."
        )
    if not isinstance(payload, Mapping):
        raise ValueError("Checkpoint payload must be a mapping.")
    encoded_bytes = json.dumps(
        dict(payload), sort_keys=True, ensure_ascii=False, separators=(",", ":")
    ).encode("utf-8")
    if len(encoded_bytes) > MAX_CHECKPOINT_BLOB_BYTES:
        raise BlobTooLarge(
            f"Checkpoint payload ({len(encoded_bytes):,} bytes) exceeds {MAX_CHECKPOINT_BLOB_BYTES:,} bytes."
        )
    ref = await blobs.put(
        encoded_bytes,
        media_type=APPLICATION_JSON_MEDIA_TYPE,
        owner=owner,
        name=normalize_blob_name(name, fallback="checkpoint.json"),
    )
    return dict(ref)


async def fetch_checkpoint_blob(
    blobs: Optional[BlobStore],
    ref: Mapping[str, Any],
) -> dict[str, Any]:
    """Fetch, digest-verify, and decode a running task checkpoint JSON payload from ``UA1_BLOBS`` (11A.10)."""

    if blobs is None:
        raise RuntimeError(
            "Reading a task checkpoint requires UA1_BLOBS, which is not configured on this host."
        )
    raw_bytes = await fetch_verified_blob(
        blobs,
        ref,
        max_bytes=MAX_CHECKPOINT_BLOB_BYTES,
        expected_media_type=APPLICATION_JSON_MEDIA_TYPE,
    )
    try:
        decoded = json.loads(raw_bytes.decode("utf-8"))
    except (ValueError, RecursionError) as exc:  # RecursionError: nesting deeper than the decoder reads
        raise BlobCorrupted(f"Checkpoint blob is not valid UTF-8 JSON: {exc}") from exc
    if not isinstance(decoded, dict):
        raise BlobCorrupted("Checkpoint blob JSON root must be an object.")
    return decoded


__all__ = [
    "APPLICATION_JSON_MEDIA_TYPE",
    "DEFAULT_MEDIA_TYPE",
    "INLINE_ANSWER_MAX_JSON_BYTES",
    "INLINE_ROOT_REQUEST_MAX_JSON_BYTES",
    "INLINE_TEXT_MAX_CHARS",
    "MAX_ANSWER_TEXT_BLOB_BYTES",
    "EncodedRootRequest",
    "MAX_CHECKPOINT_BLOB_BYTES",
    "MAX_OUTGOING_BLOB_BYTES",
    "MAX_ROOT_REQUEST_BLOB_BYTES",
    "MAX_TASK_ATTACHMENT_BYTES",
    "MAX_TEMPLATE_VARIANT_BLOB_BYTES",
    "MAX_TEMPLATE_VARIANT_JSON_DEPTH",
    "OFFLOADED_PREVIEW_MAX_UTF8_BYTES",
    "RootRequestBlobPayload",
    "TEXT_PLAIN_MEDIA_TYPE",
    "attachment_to_blob_task_attachment",
    "blob_owner_from_authority",
    "canonical_sha256_b64url",
    "decode_long_text_blob",
    "decode_protocol1_attachment",
    "decode_protocol1_attachments",
    "decode_root_request_blob",
    "decode_template_variant_blob",
    "encode_long_text_blob",
    "encode_protocol1_attachment",
    "encode_protocol1_notify_attachment",
    "encode_root_request_text",
    "encode_template_variant_blob",
    "fetch_checkpoint_blob",
    "fetch_verified_blob",
    "needs_answer_text_blob",
    "needs_root_request_blob",
    "normalize_attachment_kind",
    "normalize_blob_name",
    "normalize_notify_kind",
    "normalize_sha256_for_vouch",
    "sha256_b64url_from_hex",
    "sha256_hex_from_b64url",
    "store_checkpoint_blob",
    "store_root_request_blob",
    "validate_protocol1_media_type",
]
