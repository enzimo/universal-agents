"""Neutral reviewed declarative MCP hosting contracts and state.

Hosted definitions contain JSON schemas and trusted behavior identifiers only.
They never contain Python imports, shell commands, package references, or
credential values. The secure broker owns sidecar processes and the final
authorization boundary for start/stop operations.
"""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime
import json
import logging
import os
from pathlib import Path
from typing import Any, Iterator, TypeVar

from pydantic import BaseModel, ConfigDict

from custom_messages.contracts.common_v1 import utc_now
from custom_messages.contracts.mcp_hosting_v1 import (
    HostedMCPLifecycle,
    HostedMCPStartFailureV1,
    MCPHostedServerDefinitionV1,
)
from id_generation import new_id_suffix
from ua_kernel.instance_layout import InstanceLayout


LOGGER = logging.getLogger(__name__)


class MCPHostingPaths(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True, frozen=True)

    instance_root: Path
    definitions: Path
    removed: Path
    state: Path
    tokens: Path
    logs: Path
    start_failures: Path
    lock: Path

    def ensure(self) -> None:
        for path in (
            self.definitions,
            self.removed,
            self.state,
            self.tokens,
            self.logs,
            self.start_failures,
        ):
            path.mkdir(parents=True, mode=0o700, exist_ok=True)

    def shown(self, path: Path) -> str:
        """A hosting file as reasons name it: relative to the instance root.

        Start-failure reasons reach agents' models and every person they work
        for, so they never carry the host's absolute paths (account names and
        the host's folder layout); the broker's own log has those.
        """

        return path.relative_to(self.instance_root).as_posix()


def resolve_mcp_hosting_paths(config: Any) -> MCPHostingPaths:
    """Hosted MCP server folders, derived from the instance root (``InstanceLayout``)."""

    layout = InstanceLayout.at(config.instance_root_path)
    definitions = layout.mcp_hosting_definitions_dir
    state = layout.mcp_hosting_state_dir
    return MCPHostingPaths(
        instance_root=layout.root,
        definitions=definitions,
        removed=state / "removed",
        state=state,
        tokens=state / "tokens",
        logs=state / "logs",
        start_failures=state / "start-failures",
        lock=state / ".hosting.lock",
    )


@contextmanager
def _lock(paths: MCPHostingPaths) -> Iterator[None]:
    paths.ensure()
    handle = paths.lock.open("a+", encoding="utf-8")
    try:
        try:
            import fcntl

            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        except ImportError:
            pass
        yield
    finally:
        try:
            import fcntl

            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        except ImportError:
            pass
        handle.close()


def _atomic_json(path: Path, value: BaseModel) -> None:
    temporary = path.with_name(f".{path.name}.{new_id_suffix()}.tmp")
    try:
        temporary.write_text(
            json.dumps(value.model_dump(mode="json"), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        temporary.chmod(0o600)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


_Record = TypeVar("_Record", bound=BaseModel)


def _read_if_present(path: Path, model: type[_Record]) -> _Record | None:
    """The record stored in ``path``, or ``None`` when there is none.

    Other processes delete these files while lists are read (the broker clears
    a start failure; the manager or the gateway removes a definition), and
    readers do not take the hosting lock, so a file can go away after a check
    for it or after the folder was listed. Opening it is the only check: a file
    that is gone means no record, never an error.
    """

    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return None
    return model.model_validate_json(text)


def _safe_json_path(directory: Path, identifier: str) -> Path | None:
    normalized = str(identifier or "").strip()
    if (
        not normalized
        or normalized in {".", ".."}
        or "/" in normalized
        or "\\" in normalized
        or "\x00" in normalized
    ):
        return None
    base = directory.resolve()
    candidate = (base / f"{normalized}.json").resolve(strict=False)
    if candidate.parent != base:
        return None
    return candidate


class MCPHostedServerStore:
    def __init__(self, paths: MCPHostingPaths) -> None:
        self.paths = paths
        paths.ensure()

    def list_definitions(self) -> tuple[MCPHostedServerDefinitionV1, ...]:
        """Every installed definition; one removed after the folder was listed is left out."""

        found = (
            _read_if_present(path, MCPHostedServerDefinitionV1)
            for path in sorted(self.paths.definitions.glob("mcp_host_*.json"))
        )
        return tuple(definition for definition in found if definition is not None)

    def require(self, hosted_server_id: str) -> MCPHostedServerDefinitionV1:
        path = _safe_json_path(self.paths.definitions, hosted_server_id)
        definition = (
            _read_if_present(path, MCPHostedServerDefinitionV1)
            if path is not None
            else None
        )
        if definition is None:
            raise FileNotFoundError(f"Hosted MCP definition not found: {hosted_server_id}")
        return definition

    def save(self, definition: MCPHostedServerDefinitionV1) -> MCPHostedServerDefinitionV1:
        validated = MCPHostedServerDefinitionV1.model_validate(definition)
        with _lock(self.paths):
            _atomic_json(
                self.paths.definitions / f"{validated.hosted_server_id}.json",
                validated,
            )
        return validated

    def update_lifecycle(
        self,
        hosted_server_id: str,
        lifecycle: HostedMCPLifecycle,
        *,
        principal_id: str,
    ) -> MCPHostedServerDefinitionV1:
        with _lock(self.paths):
            current = self.require(hosted_server_id)
            updated = MCPHostedServerDefinitionV1.model_validate(
                {
                    **current.model_dump(mode="python"),
                    "lifecycle": lifecycle,
                    "updated_at_utc": utc_now(),
                    "installed_by_principal_id": (
                        principal_id
                        if lifecycle == HostedMCPLifecycle.STOPPED
                        and current.lifecycle == HostedMCPLifecycle.PENDING
                        else current.installed_by_principal_id
                    ),
                    "last_transition_by_principal_id": principal_id,
                }
            )
            _atomic_json(
                self.paths.definitions / f"{updated.hosted_server_id}.json",
                updated,
            )
            return updated

    def remove_recoverably(
        self,
        hosted_server_id: str,
        *,
        principal_id: str,
    ) -> MCPHostedServerDefinitionV1:
        with _lock(self.paths):
            current = self.require(hosted_server_id)
            removed = MCPHostedServerDefinitionV1.model_validate(
                {
                    **current.model_dump(mode="python"),
                    "lifecycle": HostedMCPLifecycle.REMOVED,
                    "updated_at_utc": utc_now(),
                    "last_transition_by_principal_id": principal_id,
                }
            )
            destination = self.paths.removed / f"{removed.hosted_server_id}.json"
            _atomic_json(destination, removed)
            (self.paths.definitions / f"{removed.hosted_server_id}.json").unlink()
            return removed

    def _start_failure_path(self, hosted_server_id: str) -> Path | None:
        return _safe_json_path(self.paths.start_failures, hosted_server_id)

    def _require_start_failure_path(self, hosted_server_id: str) -> Path:
        path = self._start_failure_path(hosted_server_id)
        if path is None:
            raise ValueError(f"Invalid hosted MCP server id: {hosted_server_id!r}")
        return path

    def record_start_failure(self, hosted_server_id: str, reason: str, *, at: datetime) -> HostedMCPStartFailureV1:
        """Keep why the server's sidecar could not start (the broker, for a server set to run)."""

        path = self._require_start_failure_path(hosted_server_id)
        failure = HostedMCPStartFailureV1(hosted_server_id=hosted_server_id, reason=reason[:4000], failed_at=at)
        with _lock(self.paths):
            _atomic_json(path, failure)
        return failure

    def clear_start_failure(self, hosted_server_id: str) -> None:
        """Forget the last start failure: the sidecar started, or the server was stopped."""

        path = self._require_start_failure_path(hosted_server_id)
        with _lock(self.paths):
            path.unlink(missing_ok=True)

    def start_failure(self, hosted_server_id: str) -> HostedMCPStartFailureV1 | None:
        """Why the server's sidecar last could not start, or ``None`` after a start or a stop cleared it."""

        path = self._start_failure_path(hosted_server_id)
        if path is None:
            return None
        return _read_if_present(path, HostedMCPStartFailureV1)




def resolve_hosted_broker_config(config: Any, hosted_server_id: str) -> dict[str, Any]:
    """Return broker-only transport material, including the sidecar bearer token."""

    paths = resolve_mcp_hosting_paths(config)
    definition = MCPHostedServerStore(paths).require(hosted_server_id)
    token_path = paths.tokens / f"{definition.hosted_server_id}.token"
    if not token_path.is_file():
        raise PermissionError("Hosted MCP sidecar token has not been provisioned.")
    token = token_path.read_text(encoding="utf-8").strip()
    if not token:
        raise PermissionError("Hosted MCP sidecar token is empty.")
    return {
        "name": definition.server_name,
        "transport": "streamable_http",
        "server_url": f"http://{definition.bind_host}:{definition.port}/mcp",
        "headers": {"Authorization": f"Bearer {token}"},
        "tool_name_prefix": definition.server_name,
        "include_tools": [tool.name for tool in definition.tools],
    }

__all__ = [
    "MCPHostedServerStore",
    "MCPHostingPaths",
    "resolve_hosted_broker_config",
    "resolve_mcp_hosting_paths",
]

