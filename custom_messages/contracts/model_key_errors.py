"""Pure model-key lookup and rejection error contracts (DT, CP6d)."""

from __future__ import annotations

from typing import Protocol

from custom_messages.contracts.chat_commands import MODEL_KEY_COMMAND, OWN_MODEL_COMMAND
from custom_messages.contracts.model_keys_v1 import KeySource
from ua_kernel.provider_errors import ModelKeyError


class _EndpointLike(Protocol):
    @property
    def address(self) -> str: ...

    @property
    def host(self) -> str: ...


class _ResolvedKeyLike(Protocol):
    @property
    def source(self) -> KeySource: ...

    @property
    def env_var(self) -> str | None: ...


class BrokerUnreachable(OSError):
    """The broker did not answer (not running yet, or down)."""


class BrokerNotConfigured(RuntimeError):
    """This process has no broker address or token, so only environment variables give keys."""


def rejection_message(host: str, source: KeySource, env_var: str | None) -> str:
    """What the person is told when the provider at ``host`` refused the key, and who fixes it."""

    if source is KeySource.ENVIRONMENT:
        return (
            f"The model provider at {host} rejected the key in the {env_var} environment variable, so this "
            f"request did not run. An administrator updates {env_var} in team.env (or its secret file) and "
            "restarts the container; then send your request again."
        )
    if source is KeySource.PERSONAL:
        return (
            f"The model provider at {host} rejected your own key, so this request did not run. Replace it, or "
            f"remove it to use the team's key, with {OWN_MODEL_COMMAND}; then send your request again."
        )
    if source is KeySource.NO_KEY_NEEDED:
        return (
            f"The model provider at {host} asked for a key, but the team saved it as needing none, so this "
            f"request did not run. An administrator can save its key with {MODEL_KEY_COMMAND}; then send your "
            "request again."
        )
    return (
        f"The model provider at {host} rejected the team's key, so this request did not run. An administrator "
        f"can save a new key with {MODEL_KEY_COMMAND}; then send your request again."
    )


class ModelKeyRejectedError(ModelKeyError):
    """The provider refused the key: who fixes it depends on where the key came from."""

    def __init__(self, endpoint: _EndpointLike, resolved: _ResolvedKeyLike, status_code: int | None) -> None:
        self.address = endpoint.address
        self.host = endpoint.host
        self.source = resolved.source
        self.env_var = resolved.env_var
        self.status_code = status_code
        super().__init__(rejection_message(endpoint.host, resolved.source, resolved.env_var))


__all__ = [
    "BrokerNotConfigured",
    "BrokerUnreachable",
    "ModelKeyRejectedError",
    "rejection_message",
]
