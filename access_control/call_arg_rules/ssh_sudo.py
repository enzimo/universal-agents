"""Pure call-argument validation rules for ``run_execution_ssh_sudo`` (DP5, CP6d).

Shared by ``runtime_hosting.ssh_operations`` (broker execution) and
``custom_agents.call_access_checks`` (pre-tool access validation).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import re
from typing import Any

from custom_messages.contracts.execution_v1 import (
    SSHSecretRecipe,
    parse_ssh_secret_recipe,
)
from ua_kernel.ssh_network import FORBIDDEN_EXTRA_SECRET_FIELDS

_TAILSCALE_HOSTNAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9-]{0,62}\Z")
_TAILSCALE_TAG_RE = re.compile(r"^tag:[A-Za-z0-9][A-Za-z0-9_-]{0,62}\Z")
_ALLOWED_TAILSCALE_PARAM_KEYS = frozenset(
    {"hostname", "advertise_tags", "ssh", "accept_routes", "accept_dns", "reset"}
)
SUDO_RECIPE_REQUIRED_FIELD: dict[SSHSecretRecipe, str] = {
    SSHSecretRecipe.TAILSCALE_UP: "tailscale_auth_key",
}


@dataclass(frozen=True)
class ValidatedSudoCallArgs:
    """Normalized and validated ``run_sudo`` arguments shared by the broker and pre-tool planner."""

    command: str | None
    secret_recipe: SSHSecretRecipe | None
    extra_secret_field: str | None


def validate_tailscale_up_params(params: Mapping[str, Any] | None) -> tuple[str, ...]:
    """Validate non-secret flags for the broker-written ``tailscale_up`` recipe."""

    if not params:
        return ()
    unknown = sorted(set(params) - _ALLOWED_TAILSCALE_PARAM_KEYS)
    if unknown:
        raise ValueError(
            "Unsupported tailscale_up recipe parameters: " + ", ".join(unknown)
        )
    flags: list[str] = []
    hostname = params.get("hostname")
    if hostname is not None:
        cleaned_host = str(hostname).strip()
        if not _TAILSCALE_HOSTNAME_RE.fullmatch(cleaned_host):
            raise ValueError(
                "tailscale_up hostname must be 1-63 letters, digits, or hyphens (starting with letter/digit)."
            )
        flags.extend(("--hostname", cleaned_host))
    tags = params.get("advertise_tags")
    if tags is not None:
        if not isinstance(tags, (list, tuple)) or not tags:
            raise ValueError("tailscale_up advertise_tags must be a non-empty list of tag:<name> strings.")
        cleaned_tags: list[str] = []
        for raw_tag in tags:
            tag = str(raw_tag or "").strip()
            if not _TAILSCALE_TAG_RE.fullmatch(tag):
                raise ValueError(f"Invalid Tailscale tag: {tag!r}.")
            cleaned_tags.append(tag)
        flags.extend(("--advertise-tags", ",".join(cleaned_tags)))
    for key, flag in (
        ("ssh", "--ssh"),
        ("accept_routes", "--accept-routes"),
        ("reset", "--reset"),
    ):
        value = params.get(key)
        if value is not None:
            if not isinstance(value, bool):
                raise ValueError(f"tailscale_up parameter {key!r} must be a boolean.")
            if value:
                flags.append(flag)
    accept_dns = params.get("accept_dns")
    if accept_dns is not None:
        if not isinstance(accept_dns, bool):
            raise ValueError("tailscale_up parameter 'accept_dns' must be a boolean.")
        flags.append("--accept-dns=true" if accept_dns else "--accept-dns=false")
    return tuple(flags)


def validate_sudo_secret_recipe_params(
    recipe: SSHSecretRecipe,
    params: Mapping[str, Any] | None,
) -> tuple[str, ...]:
    """Validate non-secret parameters for an approved broker SSH secret recipe."""

    if params is not None and not isinstance(params, Mapping):
        raise ValueError("recipe_params must be a JSON object.")
    if recipe != SSHSecretRecipe.TAILSCALE_UP:
        raise ValueError(f"Unsupported SSH secret recipe: {recipe!r}.")
    return validate_tailscale_up_params(params)


def validate_sudo_call_args(
    *,
    command: str | None = None,
    secret_recipe: SSHSecretRecipe | str | None = None,
    recipe_params: Mapping[str, Any] | None = None,
    extra_secret_field: str | None = None,
) -> ValidatedSudoCallArgs:
    """Normalize and validate ``run_sudo`` arguments (shared by ``SSHBroker.run_sudo`` and pre-tool checks)."""

    normalized_cmd = str(command or "").strip() or None
    normalized_extra = str(extra_secret_field or "").strip() or None
    if isinstance(secret_recipe, SSHSecretRecipe):
        parsed_recipe: SSHSecretRecipe | None = secret_recipe
    else:
        raw_recipe = str(secret_recipe or "").strip()
        parsed_recipe = parse_ssh_secret_recipe(raw_recipe) if raw_recipe else None

    if normalized_extra is not None:
        if normalized_extra in FORBIDDEN_EXTRA_SECRET_FIELDS:
            raise PermissionError(
                f"Credential field {normalized_extra!r} is permanently forbidden as extra_secret_field."
            )
        if parsed_recipe is None:
            raise PermissionError(
                "Sealbox secrets are never piped to arbitrary agent-written commands. "
                "Use an admin-approved broker secret_recipe (for example 'tailscale_up') instead."
            )
        expected_field = SUDO_RECIPE_REQUIRED_FIELD[parsed_recipe]
        if normalized_extra != expected_field:
            raise ValueError(
                f"Secret recipe {parsed_recipe.value!r} requires field {expected_field!r}, not {normalized_extra!r}."
            )

    if parsed_recipe is not None:
        if normalized_cmd is not None:
            raise ValueError(
                "Do not pass free command text together with a broker secret_recipe."
            )
        validate_sudo_secret_recipe_params(parsed_recipe, recipe_params)
    elif normalized_cmd is None:
        raise ValueError("run_sudo requires either a command or an approved secret_recipe.")
    elif recipe_params is not None:
        raise ValueError(
            "recipe_params can only be used with an approved broker secret_recipe."
        )

    return ValidatedSudoCallArgs(
        command=normalized_cmd,
        secret_recipe=parsed_recipe,
        extra_secret_field=normalized_extra,
    )


__all__ = [
    "SUDO_RECIPE_REQUIRED_FIELD",
    "ValidatedSudoCallArgs",
    "validate_sudo_call_args",
    "validate_sudo_secret_recipe_params",
    "validate_tailscale_up_params",
]
