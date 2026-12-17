"""Per-agent knowledge base write limits shared by settings and storage."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class KnowledgeWriteLimits(BaseModel):
    """Per-agent write limits, checked inside the store's write transaction.

    The store counts recorded writes, so the limits hold across processes and
    restarts. People editing in the gateway are not rate limited; size limits
    apply to everyone.
    """

    model_config = ConfigDict(extra="forbid")

    window_minutes: int = Field(default=30, ge=1, le=1440)
    # Edits one agent may make to the same page within the window.
    page_edits_per_agent: int = Field(default=5, ge=1, le=1000)
    # All knowledge writes (pages, notes, contributions, archives) one agent may make per hour.
    writes_per_agent_per_hour: int = Field(default=30, ge=1, le=10000)
    # New pages (direct or proposed) one person's request may create.
    new_pages_per_work: int = Field(default=20, ge=1, le=1000)
    # Applied or proposed archives one agent may make per hour.
    archives_per_agent_per_hour: int = Field(default=5, ge=1, le=1000)
    # An edit equal to the current text or one of this many earlier revisions is refused.
    recent_revisions_compared: int = Field(default=5, ge=1, le=100)
    # More than this many edits within the window from at least two agents freezes the page.
    edit_war_edits: int = Field(default=8, ge=2, le=1000)
    # How long a frozen page refuses agent edits (agents add notes instead).
    edit_war_freeze_minutes: int = Field(default=60, ge=1, le=10080)
    max_title_chars: int = Field(default=120, ge=10, le=1000)
    max_summary_chars: int = Field(default=300, ge=20, le=4000)
    max_body_chars: int = Field(default=24000, ge=1000, le=500000)
    max_note_chars: int = Field(default=2000, ge=100, le=50000)
    max_tags: int = Field(default=10, ge=0, le=100)


__all__ = ["KnowledgeWriteLimits"]
