"""Cross-layer port Protocol for reading validated outgoing attachment bytes (CP4)."""

from __future__ import annotations

from typing import Any, Protocol


class GatewayAttachmentReaderPort(Protocol):
    """Port implemented by ``assistant_gateway.attachments`` (DP1) for link-safe attachment reads."""

    def read_outgoing_attachment_bytes(
        self,
        attachment: Any,
        *,
        config: Any,
        person_id: str | None,
    ) -> tuple[bytes, str, str, str]:
        """Validate and read an outgoing attachment without following symlinks.

        Returns ``(data, filename, content_type, kind)`` for upload to ``UA1_BLOBS`` on protocol 1.
        """


__all__ = ["GatewayAttachmentReaderPort"]
