"""Cross-layer port Protocol for Landlock command sandboxing (P19)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Protocol


class SandboxedCommandProtocol(Protocol):
    """Minimal prepared-command contract returned by ``CodeSandboxPort``."""

    @property
    def argv(self) -> Sequence[str]:
        """Command argument vector wrapped with the sandbox helper."""

    @property
    def env(self) -> Mapping[str, str]:
        """Environment variables for the wrapped command."""


class CodeSandboxPort(Protocol):
    """Port implemented by ``custom_tools.code_sandbox`` (DP7a)."""

    def prepare_sandboxed_command(
        self,
        argv: Sequence[str],
        *,
        task_roots: Sequence[Any],
        env: Mapping[str, str],
        settings_env: Mapping[str, str],
        network: bool,
        scratch_dir: str,
    ) -> SandboxedCommandProtocol:
        """Wrap ``argv`` in the code sandbox or raise ``CodeSandboxUnavailable``."""


__all__ = ["CodeSandboxPort", "SandboxedCommandProtocol"]
