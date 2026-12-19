"""Gateway-owned presentation transcript records.

The records in this module deliberately contain no SQL, HTTP, Pydantic, or
browser concepts.  They are the stable, persistence-neutral records the
transcript service and the stores share, so either side can change how it
works without changing them.
"""

from __future__ import annotations

from dataclasses import dataclass


TRANSCRIPT_SCHEMA_VERSION = 1
TRANSCRIPT_CHANNEL_WEBSITE = "website"
TRANSCRIPT_CHAT_WEB = "web-chat"
TRANSCRIPT_ROLE_USER = "user"
TRANSCRIPT_ROLE_ASSISTANT = "assistant"
TRANSCRIPT_ROLE_SYSTEM = "system"
TRANSCRIPT_SOURCE_CLIENT_REQUEST = "client_request"
# An access review announcement: its source id is the access request id, so
# the Web Chat card finds the request again after a reload.
TRANSCRIPT_SOURCE_ACCESS_REVIEW = "access_review"
TRANSCRIPT_SOURCE_DELIVERY_EVENT = "delivery_event"
# A reply the gateway records for a request it carried (the default).
TRANSCRIPT_SOURCE_GATEWAY_RESPONSE = "gateway_response"
# The gateway's own replies to the person's slash commands and local requests
# (``GatewayTranscriptService.append_local_exchange`` and
# ``WebsiteSessionApplication.record_local_response``).
TRANSCRIPT_SOURCE_GATEWAY_COMMAND = "gateway_command"
TRANSCRIPT_SOURCE_GATEWAY_LOCAL_RESPONSE = "gateway_local_response"
# The gateway's (or the team lead's) answer to a message the person sent while
# a request ran: "will be passed to it", accepted or refused. Marked when it is
# written, because the team's own pause asking for a reply has the same
# message type (``task_steering``) and must still wake a snoozed thread.
TRANSCRIPT_SOURCE_GUIDANCE_ANSWER = "gateway_guidance_answer"


@dataclass(frozen=True)
class TranscriptAttachmentReference:
    """Display-safe reference to attachment bytes stored outside a transcript."""

    attachment_id: str
    filename: str
    content_type: str
    kind: str
    size_bytes: int | None = None
    caption: str | None = None


@dataclass(frozen=True)
class TranscriptKnowledgeViewSummary:
    """Display-only summary of the Knowledge page view sent with a Web Chat message.

    Stores page coordinates, title, section metadata, and counts only — never
    highlighted selection text or block snippets.
    """

    page: str
    revision: int
    title: str
    section_heading: str | None = None
    section_slug: str | None = None
    section_pinned: bool = False
    block_count: int = 0
    selection_char_count: int = 0


@dataclass(frozen=True)
class TranscriptAppendRequest:
    """Application-owned input for one idempotent transcript append."""

    message_id: str
    session_key: str
    conversation_id: str | None
    owner_canonical_user_id: str
    channel_name: str
    chat_id: str
    role: str
    content: str
    message_type: str
    message_level: str
    correlation_id: str | None
    source_kind: str
    source_id: str
    idempotency_key: str
    attachment_references: tuple[TranscriptAttachmentReference, ...] = ()
    delivery_status: str = "presented"
    reply_to_message_id: str | None = None
    knowledge_view_summary: TranscriptKnowledgeViewSummary | None = None
    created_at_utc: str | None = None


@dataclass(frozen=True)
class GatewayTranscriptMessage:
    """One immutable user-visible message in gateway presentation order."""

    schema_version: int
    message_id: str
    session_key: str
    conversation_id: str | None
    owner_canonical_user_id: str
    channel_name: str
    chat_id: str
    session_sequence: int
    event_sequence: int
    role: str
    content: str
    message_type: str
    message_level: str
    correlation_id: str | None
    source_kind: str
    source_id: str
    idempotency_key: str
    attachment_references: tuple[TranscriptAttachmentReference, ...]
    delivery_status: str
    reply_to_message_id: str | None
    created_at_utc: str
    knowledge_view_summary: TranscriptKnowledgeViewSummary | None = None


@dataclass(frozen=True)
class TranscriptStreamState:
    """Persistent identity and high-water mark for one gateway transcript."""

    stream_id: str
    latest_event_sequence: int
