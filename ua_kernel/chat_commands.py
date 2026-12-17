"""Pure chat command string constants shared across configuration, gateway, broker, and agents."""

from __future__ import annotations

from typing import Literal

# Whose account agents use for each service, and the administrators' change (``access_control.account_sharing``).
ACCOUNTS_COMMAND = "/accounts"
ACCOUNTS_SHARE = "share"
ACCOUNTS_PRIVATE = "private"
# The subject ``/accounts`` takes for the team's model keys.
ACCOUNTS_MODEL_SUBJECT = "model"


def accounts_command(action: Literal["share", "private"], subject: str) -> str:
    """``/accounts share|private <tool_id|model>``."""

    return f"{ACCOUNTS_COMMAND} {action} {subject}"


__all__ = [
    "ACCOUNTS_COMMAND",
    "ACCOUNTS_MODEL_SUBJECT",
    "ACCOUNTS_PRIVATE",
    "ACCOUNTS_SHARE",
    "accounts_command",
]
