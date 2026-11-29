"""attachments v1 contracts, independent of runtime hosts and SDKs."""

import base64
from datetime import datetime
from datetime import timezone
import re
from pydantic import BaseModel
from pydantic import Field
from typing import Any
from typing import Dict
from typing import List
from typing import Literal
from typing import Optional


AttachmentKind = Literal["image", "document", "audio", "video", "other"]


AttachmentStorageType = Literal["local", "nats_object", "blob"]


AttachmentOrigin = Literal[
    "web_chat", "telegram", "discord", "whatsapp", "signal", "photon", "cli", "other"
]

_HEX_SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")
_B64URL_SHA256_RE = re.compile(r"^[A-Za-z0-9_-]{43}$")
_MEDIA_TYPE_RE = re.compile(
    r"^[a-z0-9][a-z0-9!#$&^_.+-]{0,63}/[a-z0-9][a-z0-9!#$&^_.+-]{0,63}$"
)
_VALID_KINDS = frozenset({"image", "document", "audio", "video", "other"})


class AttachmentStorageRef(BaseModel):
    """Structured reference to attachment bytes stored outside NATS messages."""

    storage_type: AttachmentStorageType = Field(
        description="Storage backend for this attachment reference."
    )
    path: Optional[str] = Field(
        default=None, description="Local filesystem path when storage_type is local."
    )
    bucket: Optional[str] = Field(
        default=None,
        description="NATS Object Store bucket when storage_type is nats_object.",
    )
    object_name: Optional[str] = Field(
        default=None,
        description="NATS Object Store object name when storage_type is nats_object.",
    )
    sha256: Optional[str] = Field(
        default=None,
        description="Unpadded base64url SHA-256 digest in UA1_BLOBS when storage_type is blob.",
    )
    size: Optional[int] = Field(
        default=None,
        description="Exact byte size in UA1_BLOBS when storage_type is blob.",
    )
    media_type: Optional[str] = Field(
        default=None,
        description="MIME media type recorded on the protocol 1 blob_ref when storage_type is blob.",
    )
    name: Optional[str] = Field(
        default=None,
        description="Optional filename recorded on the protocol 1 blob_ref when storage_type is blob.",
    )


class UserTaskAttachment(BaseModel):
    """User-provided attachment metadata for Task and TaskSteering payloads."""

    attachment_id: str = Field(
        description="Stable gateway-generated attachment identifier."
    )
    filename: str = Field(description="Sanitized user-visible filename.")
    content_type: str = Field(
        default="application/octet-stream", description="Resolved MIME content type."
    )
    kind: AttachmentKind = Field(
        default="other", description="High-level attachment kind."
    )
    size_bytes: int = Field(description="Attachment byte size.")
    sha256: str = Field(description="SHA-256 digest of the attachment bytes.")
    created_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    origin: AttachmentOrigin = Field(
        default="web_chat", description="Surface that originated this attachment."
    )
    storage_refs: List[AttachmentStorageRef] = Field(default_factory=list)
    caption: Optional[str] = Field(
        default=None, description="Optional user-supplied attachment caption."
    )

    def local_path(self) -> Optional[str]:
        for ref in self.storage_refs:
            if ref.storage_type == "local" and ref.path:
                return ref.path
        return None

    def blob_ref(self) -> Optional[Dict[str, Any]]:
        """Return the protocol 1 ``UA1_BLOBS`` ``blob_ref`` mapping when backed by a blob."""
        for ref in self.storage_refs:
            if (
                ref.storage_type == "blob"
                and ref.sha256
                and ref.size is not None
                and ref.media_type
            ):
                payload: Dict[str, Any] = {
                    "sha256": ref.sha256,
                    "size": int(ref.size),
                    "media_type": ref.media_type,
                }
                if ref.name:
                    payload["name"] = ref.name
                return payload
        return None

    def to_blob_attachment(self) -> "UserTaskAttachment":
        """Return a canonical blob-backed copy matching protocol 1 wire decode (no local paths)."""
        raw_ct = str(self.content_type or "").split(";", 1)[0].strip().lower()
        media_type = raw_ct if _MEDIA_TYPE_RE.fullmatch(raw_ct) else "application/octet-stream"
        filename = (str(self.filename or "").strip() or self.attachment_id)[:255]
        raw_sha = str(self.sha256 or "").strip()
        if _HEX_SHA256_RE.fullmatch(raw_sha):
            raw_bytes = bytes.fromhex(raw_sha)
            b64_sha = base64.urlsafe_b64encode(raw_bytes).rstrip(b"=").decode("ascii")
            hex_sha = raw_bytes.hex()
        elif _B64URL_SHA256_RE.fullmatch(raw_sha):
            padded = raw_sha + "=" * (-len(raw_sha) % 4)
            raw_bytes = base64.urlsafe_b64decode(padded.encode("ascii"))
            if len(raw_bytes) != 32:
                raise ValueError(f"Invalid SHA-256 digest length for attachment {self.attachment_id!r}")
            b64_sha = raw_sha
            hex_sha = raw_bytes.hex()
        else:
            raise ValueError(f"Attachment {self.attachment_id!r} requires a valid SHA-256 digest, got {self.sha256!r}")
        kind: AttachmentKind = self.kind if self.kind in _VALID_KINDS else "other"
        caption = (
            str(self.caption).strip()[:1000]
            if self.caption and str(self.caption).strip()
            else None
        )
        return self.model_copy(
            update={
                "filename": filename,
                "content_type": media_type,
                "kind": kind,
                "sha256": hex_sha,
                "caption": caption,
                "storage_refs": [
                    AttachmentStorageRef(
                        storage_type="blob",
                        sha256=b64_sha,
                        size=int(self.size_bytes),
                        media_type=media_type,
                        name=filename,
                    )
                ],
            }
        )
