"""Pure CLI argument-list extraction and bounds checks shared by access_catalog and secure_tools."""

from __future__ import annotations

import os
from typing import Any, Mapping

MAX_ARGUMENTS = 120
MAX_ARGUMENT_CHARS = 20_000
MAX_TOTAL_CHARS = 200_000


def argv_from_params(params: Mapping[str, Any], *, cli: str) -> list[str]:
    """The caller's argument list for ``<cli>.exec``, with size limits.

    The catalog resolves the level and the broker checks and runs the command
    from this same list, so the level decided is the level of what runs.
    """

    raw_argv = params.get("argv")
    if raw_argv is None:
        raw_argv = params.get("args")
    if isinstance(raw_argv, str):
        raise ValueError(f"{cli}.exec requires argv as a list of arguments, not a shell string")
    if not isinstance(raw_argv, list):
        raise ValueError(f"{cli}.exec requires argv as a list of arguments")
    argv: list[str] = []
    total = 0
    for index, raw_value in enumerate(raw_argv):
        if raw_value is None:
            raise ValueError(f"{cli}.exec argv[{index}] must not be null")
        value = str(raw_value)
        if not value:
            raise ValueError(f"{cli}.exec argv[{index}] must not be empty")
        if "\x00" in value:
            raise ValueError(f"{cli}.exec argv[{index}] contains a NUL byte")
        if len(value) > MAX_ARGUMENT_CHARS:
            raise ValueError(f"{cli}.exec argv[{index}] is too large")
        total += len(value)
        argv.append(value)
    if not argv:
        raise ValueError(f"{cli}.exec requires at least one argv entry after the {cli} executable")
    if len(argv) > MAX_ARGUMENTS:
        raise ValueError(f"{cli}.exec accepts at most {MAX_ARGUMENTS} argv entries")
    if total > MAX_TOTAL_CHARS:
        raise ValueError(f"{cli}.exec argv is too large")
    if os.path.basename(argv[0]) == cli:
        raise ValueError(f"{cli}.exec argv must not include the {cli} executable name")
    return argv


__all__ = [
    "MAX_ARGUMENTS",
    "MAX_ARGUMENT_CHARS",
    "MAX_TOTAL_CHARS",
    "argv_from_params",
]
