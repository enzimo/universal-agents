"""Stateless fail-closed ``PortSlot`` helper class for consumer-layer port bindings.

This module defines only the generic class and holds zero module-level mutable
state. Consumer packages instantiate ``PortSlot`` at module scope only for
stateless module-level helpers that have no service receiver; every instantiated
slot must declare a non-empty ``required_for`` set of ``ProcessKind`` values and
be listed in ``runtime_wiring.bootstrap.ALL_PORT_SLOTS`` (enforced by
``tests/test_runtime_architecture_boundaries.py``) so ``assert_ports_wired()``
verifies startup completeness synchronously before serving traffic.
"""

from __future__ import annotations

import threading
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Generic, TypeVar

from ua_kernel.ports.errors import ProcessKind, UnwiredPortError

T = TypeVar("T")


class PortSlot(Generic[T]):
    """Thread-safe, fail-closed slot holding one wired implementation of a port Protocol."""

    __slots__ = ("_impl", "_lock", "_name", "_required_for", "_unwired_message")

    def __init__(
        self,
        name: str,
        *,
        required_for: frozenset[ProcessKind],
        unwired_message: str | None = None,
    ) -> None:
        if not required_for:
            raise ValueError(
                f"PortSlot {name!r} must declare at least one ProcessKind in required_for."
            )
        self._name = name
        self._required_for = frozenset(required_for)
        self._unwired_message = unwired_message
        self._lock = threading.Lock()
        self._impl: T | None = None

    @property
    def name(self) -> str:
        return self._name

    @property
    def required_for(self) -> frozenset[ProcessKind]:
        return self._required_for

    def is_bound(self) -> bool:
        return self._impl is not None

    def bind(self, impl: T) -> None:
        """Bind the concrete port implementation during process startup.

        Idempotent when called again with the exact same implementation object;
        raises ``RuntimeError`` if a different object attempts to replace a live
        binding (use ``override()`` in tests when replacing an implementation).
        """
        with self._lock:
            if self._impl is not None and self._impl is not impl:
                raise RuntimeError(
                    f"PortSlot {self._name!r} is already bound to a different implementation; "
                    "silent rebinding is forbidden in production (use override() in tests)."
                )
            self._impl = impl

    def clear(self) -> None:
        """Unbind the slot (for test isolation only)."""
        with self._lock:
            self._impl = None

    def require(self) -> T:
        """Return the bound implementation or fail closed with ``UnwiredPortError``."""
        impl = self._impl
        if impl is None:
            raise UnwiredPortError(self._name, self._unwired_message)
        return impl

    @contextmanager
    def override(self, impl: T | None) -> Iterator[None]:
        """Temporarily replace or clear the bound implementation (for tests)."""
        with self._lock:
            previous = self._impl
            self._impl = impl
        try:
            yield
        finally:
            with self._lock:
                self._impl = previous
