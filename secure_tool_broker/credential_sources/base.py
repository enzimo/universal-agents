"""Provider-neutral credential source contracts for secure broker automations.

Every adapter runs a password-manager CLI with values an agent supplied (an
item id, a folder, a search text). A value that starts with ``-`` would be read
by the CLI as one of its own options: for example ``-address=https://example``
makes the Vault CLI send the person's Vault token to that server. Adapters
therefore refuse such values before running anything
(``refuse_option_like``); no item, folder or field name needs a leading dash.
An adapter that reshapes a value first (the Vault adapter drops surrounding
slashes) checks the argument it built as well, since ``/-address=...`` only
starts with a dash afterwards.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Protocol

from secure_tool_broker.auth_models import AuthStatus
from secure_tools.providers import ToolResult


LOGGER = logging.getLogger(__name__)

CREDENTIAL_ARGUMENT_REJECTED = "credential_argument_rejected"


def refuse_option_like(provider: str, **values: object) -> ToolResult | None:
    """A refusal when any named value would be read as a command-line option, else None.

    The refusal names the parameter, never its value.
    """

    for name, value in values.items():
        if not str(value or "").strip().startswith("-"):
            continue
        LOGGER.warning(
            "Refused a credential source value that starts with '-': the CLI would read it as an option. "
            "event=credential_source_option_like_refused provider=%s parameter=%s",
            provider,
            name,
        )
        return ToolResult(
            status="error",
            error=(
                f"The {name} value cannot start with '-': the {provider} command would read it as one of its "
                "own options. Give the item, folder or field by its name or id."
            ),
            content={"error_code": CREDENTIAL_ARGUMENT_REJECTED, "provider": provider, "parameter": name},
        )
    return None


def refuse_option_like_ref(provider: str, ref: "CredentialRef", **extra: object) -> ToolResult | None:
    """``refuse_option_like`` for the parts of an item reference an adapter passes to its CLI."""

    return refuse_option_like(
        provider, item_id=ref.item_id, item_name=ref.item_name, vault=ref.vault, folder=ref.folder, **extra
    )


def refuse_option_like_search(provider: str, request: "CredentialSearchRequest") -> ToolResult | None:
    """``refuse_option_like`` for the parts of a search an adapter passes to its CLI."""

    return refuse_option_like(
        provider,
        query=request.query,
        vault=request.vault,
        folder=request.folder,
        key=request.key,
        name=request.name,
        username=request.username,
    )


@dataclass(frozen=True)
class CredentialRef:
    source_provider: str
    item_id: str | None = None
    item_name: str | None = None
    vault: str | None = None
    folder: str | None = None
    owner_scope_kind: str | None = None
    owner_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_provider": self.source_provider,
            "item_id": self.item_id,
            "item_name": self.item_name,
        }


@dataclass(frozen=True)
class SecretFieldMetadata:
    field_ref: str
    label: str
    kind: str
    secret_value_present: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "field_ref": self.field_ref,
            "label": self.label,
            "kind": self.kind,
            "secret_value_present": self.secret_value_present,
        }


@dataclass(frozen=True)
class CredentialMetadata:
    credential_ref: CredentialRef
    display_name: str
    username: str | None
    username_present: bool
    urls: tuple[str, ...]
    domains: tuple[str, ...]
    vault: str | None
    folder: str | None
    tags: tuple[str, ...]
    item_type: str | None
    revision_date: str | None
    secret_fields: tuple[SecretFieldMetadata, ...]
    supported_automations: tuple[dict[str, Any], ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "credential_ref": self.credential_ref.to_dict(),
            "display_name": self.display_name,
            "username": self.username,
            "username_present": self.username_present,
            "urls": list(self.urls),
            "domains": list(self.domains),
            "vault": self.vault,
            "folder": self.folder,
            "tags": list(self.tags),
            "item_type": self.item_type,
            "revision_date": self.revision_date,
            "secret_fields": [field.to_dict() for field in self.secret_fields],
            "supported_automations": [dict(automation) for automation in self.supported_automations],
        }


@dataclass(frozen=True)
class CredentialSearchRequest:
    query: str = ""
    limit: int = 50
    vault: str | None = None
    folder: str | None = None
    key: str | None = None
    name: str | None = None
    username: str | None = None
    include_archived: bool = False
    owner_scope_kind: str | None = None
    owner_id: str | None = None


@dataclass(frozen=True)
class CredentialSecretRequest:
    ref: CredentialRef
    field_ref: str = "password"
    owner_scope_kind: str | None = None
    owner_id: str | None = None


@dataclass(frozen=True)
class CredentialAutomationMetadata:
    target_provider: str
    target_action: str
    description: str

    def to_dict(self) -> dict[str, str]:
        return {
            "target_provider": self.target_provider,
            "target_action": self.target_action,
            "description": self.description,
        }


GITHUB_AUTH_AUTOMATION = CredentialAutomationMetadata(
    target_provider="github",
    target_action="auth.login",
    description="Log the broker-owned gh CLI in using this credential.",
)


class CredentialSource(Protocol):
    name: str

    def auth_status(self) -> AuthStatus:
        ...

    def search(self, request: CredentialSearchRequest) -> ToolResult:
        ...

    def get_metadata(self, ref: CredentialRef) -> ToolResult:
        ...

    def get_secret(self, request: CredentialSecretRequest) -> str | ToolResult:
        ...


_CREDENTIAL_SOURCES: dict[str, CredentialSource] = {}
_CREDENTIAL_SOURCE_ALIASES: dict[str, str] = {
    "bw": "bitwarden",
    "1password": "onepassword",
    "1password-cli": "onepassword",
    "op": "onepassword",
    "keepassxc": "keepass",
    "keepassxc-cli": "keepass",
    "hashicorp-vault": "vault",
    "sealbox-cli": "sealbox",
}


def normalize_credential_source_name(name: str) -> str:
    source_name = str(name or "").strip().lower()
    return _CREDENTIAL_SOURCE_ALIASES.get(source_name, source_name)


def register_credential_source(source: CredentialSource) -> None:
    _CREDENTIAL_SOURCES[normalize_credential_source_name(source.name)] = source


def get_credential_source(name: str) -> CredentialSource | None:
    return _CREDENTIAL_SOURCES.get(normalize_credential_source_name(name))


def list_credential_sources() -> list[str]:
    return sorted(_CREDENTIAL_SOURCES)
