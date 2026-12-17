"""Narrow, cohesive cross-layer ``typing.Protocol`` ports and frozen DTOs.

Every Protocol in this package obeys invariants enforced by
``tests/test_runtime_architecture_boundaries.py``:
- at most 10 combined members (own + inherited);
- zero leading-underscore private attribute or method names;
- zero upward project imports (runtime or ``TYPE_CHECKING``);
- zero module-level mutable state (``PortSlot`` instances live only in their
  consumer packages, never at module scope in ``ua_kernel``).
"""

from __future__ import annotations

from ua_kernel.ports.errors import ProcessKind, UnwiredPortError

__all__ = [
    "ProcessKind",
    "UnwiredPortError",
]
