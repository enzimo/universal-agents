"""Shared deduplication scoping for open credential / account setup forms (11A.12, B11, CG-3).

Both ``GatewayCredentialWorkflow`` (authoritative open-form deduplication and multi-waiter
delivery) and the lead's local ``WorkLedger`` (display-only ``other_request_form`` wait
tracking) compute the exact same dedupe key from a credential form request:

- Deletion flows (``CREDENTIAL_DELETION_FLOWS``) are never deduplicated.
- Sign-in tools in ``secure_tools.auth_methods.SIGN_IN_TOOLS`` (GitHub, Google, X) are
  **always personal** — even if ``store_target`` or ``source`` mentions ``team`` — because
  personal OAuth/web sign-in belongs to each person individually.
- Team shared accounts deduplicate per ``(team_id, credential_key)`` so multiple team
  members' requests wait on one open team form instead of opening duplicate forms.
- All other credentials deduplicate per ``(person_id, credential_key)``.
"""

from __future__ import annotations

from custom_messages.contracts.credentials_v1 import CREDENTIAL_DELETION_FLOWS
from secure_tools.auth_methods import SIGN_IN_TOOL_BY_PROVIDER, SIGN_IN_TOOLS

_TEAM_SHARED_VALUES = frozenset({"team", "team_shared", "shared"})
_SIGN_IN_TOOL_IDS = frozenset(tool_id.strip().lower() for tool_id in SIGN_IN_TOOLS)
_SIGN_IN_PROVIDERS = frozenset(provider.strip().lower() for provider in SIGN_IN_TOOL_BY_PROVIDER)
_SIGN_IN_DISPLAY_NAMES = frozenset(
    item.display_name.strip().lower() for item in SIGN_IN_TOOLS.values()
)
# Multi-character providers whose key prefixes (e.g., "github_token", "google:oauth") unambiguously
# identify the sign-in tool; single-character "x" matches exact "x", "cli:x", or "x:" / "x/".
_MULTI_CHAR_SIGN_IN_PROVIDERS = frozenset(p for p in _SIGN_IN_PROVIDERS if len(p) > 1)


def is_sign_in_tool_credential(credential_key: str, service_name: str = "") -> bool:
    """Whether a credential request targets a personal sign-in tool from ``SIGN_IN_TOOLS``."""

    norm_key = str(credential_key or "").strip().lower()
    norm_service = str(service_name or "").strip().lower()
    for token in (norm_key, norm_service):
        if not token:
            continue
        if token in _SIGN_IN_TOOL_IDS or token in _SIGN_IN_PROVIDERS or token in _SIGN_IN_DISPLAY_NAMES:
            return True
        for tool_id in _SIGN_IN_TOOL_IDS:
            if token.startswith(f"{tool_id}:") or token.startswith(f"{tool_id}/"):
                return True
        for provider in _SIGN_IN_PROVIDERS:
            if token.startswith(f"{provider}:") or token.startswith(f"{provider}/"):
                return True
        for provider in _MULTI_CHAR_SIGN_IN_PROVIDERS:
            if token.startswith(f"{provider}_") or token.startswith(f"{provider}-"):
                return True
    return False


def is_team_shared_credential_request(
    *,
    credential_key: str,
    service_name: str = "",
    store_target: str | None = None,
    source: str | None = None,
    owner_kind: str | None = None,
) -> bool:
    """Whether a credential form targets a team-shared account rather than a personal credential.

    Always returns ``False`` for ``SIGN_IN_TOOLS`` credentials.
    """

    if is_sign_in_tool_credential(credential_key, service_name):
        return False
    norm_owner = str(owner_kind or "").strip().lower()
    if norm_owner == "team":
        return True
    if norm_owner == "person":
        return False
    for raw_hint in (store_target, source):
        hint = str(raw_hint or "").strip().lower()
        if hint in _TEAM_SHARED_VALUES or hint.startswith("team:") or hint.startswith("team/"):
            return True
    norm_key = str(credential_key or "").strip().lower()
    if norm_key.startswith("team:") or norm_key.startswith("team/"):
        return True
    return False


def credential_form_dedupe_key(
    *,
    team_id: str,
    person_id: str,
    credential_key: str,
    flow: str = "credential_collection",
    service_name: str = "",
    store_target: str | None = None,
    source: str | None = None,
    owner_kind: str | None = None,
    team_shared_override: bool | None = None,
) -> str | None:
    """Compute the canonical dedupe key for an open credential form, or ``None`` if non-deduplicable."""

    norm_flow = str(flow or "credential_collection").strip().lower()
    if norm_flow in CREDENTIAL_DELETION_FLOWS:
        return None
    norm_key = str(credential_key or "").strip().lower()
    if not norm_key:
        return None
    norm_person = str(person_id or "").strip()
    norm_team = str(team_id or "").strip()

    # SIGN_IN_TOOLS are always personal regardless of any team-shared override or hint.
    if is_sign_in_tool_credential(norm_key, service_name):
        return f"person:{norm_person}:{norm_key}" if norm_person else None

    if team_shared_override is True:
        is_team = True
    elif team_shared_override is False:
        is_team = False
    else:
        is_team = is_team_shared_credential_request(
            credential_key=norm_key,
            service_name=service_name,
            store_target=store_target,
            source=source,
            owner_kind=owner_kind,
        )

    if is_team and norm_team:
        return f"team:{norm_team}:{norm_key}"
    if not norm_person:
        return None
    return f"person:{norm_person}:{norm_key}"


__all__ = [
    "credential_form_dedupe_key",
    "is_sign_in_tool_credential",
    "is_team_shared_credential_request",
]
