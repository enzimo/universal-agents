"""Tests for fail-closed PortSlot mechanics, startup wiring completeness, and real entry-point wiring (C01, C07, C08, C10)."""

from __future__ import annotations

import subprocess
import sys
import threading
from pathlib import Path
from typing import Protocol

import pytest

from runtime_wiring import (
    assert_ports_wired,
    missing_ports_for,
    wire_ports,
)
from ua_kernel.port_slot import PortSlot
from ua_kernel.ports.errors import ProcessKind, UnwiredPortError

REPO_ROOT = Path(__file__).resolve().parents[1]


class _SamplePort(Protocol):
    def ping(self) -> str: ...


class _ImplA:
    def ping(self) -> str:
        return "a"


class _ImplB:
    def ping(self) -> str:
        return "b"


def test_port_slot_fails_closed_and_has_no_optional_fallback() -> None:
    assert not hasattr(PortSlot, "get_optional"), "get_optional() must stay deleted (C10 / A2)"

    with pytest.raises(ValueError, match="at least one ProcessKind"):
        PortSlot("sample.empty", required_for=frozenset())

    slot: PortSlot[_SamplePort] = PortSlot("sample.port", required_for=frozenset({ProcessKind.AGENT}))
    assert not slot.is_bound()

    with pytest.raises(UnwiredPortError) as exc_info:
        slot.require()
    assert isinstance(exc_info.value, RuntimeError)
    assert exc_info.value.port_name == "sample.port"
    assert "sample.port" in str(exc_info.value)


def test_port_slot_bind_is_idempotent_for_same_object_and_rejects_different_object() -> None:
    slot: PortSlot[_SamplePort] = PortSlot("sample.rebind", required_for=frozenset({ProcessKind.AGENT}))
    impl_a = _ImplA()
    impl_b = _ImplB()

    slot.bind(impl_a)
    slot.bind(impl_a)  # Idempotent for the exact same instance.
    assert slot.require() is impl_a

    with pytest.raises(RuntimeError, match="already bound to a different implementation"):
        slot.bind(impl_b)
    assert slot.require() is impl_a

    # Tests use override() for scoped replacement and clean restoration.
    with slot.override(impl_b):
        assert slot.require() is impl_b
    assert slot.require() is impl_a

    with pytest.raises(ValueError, match="boom"):
        with slot.override(None):
            assert not slot.is_bound()
            raise ValueError("boom")
    assert slot.require() is impl_a

    errors: list[BaseException] = []

    def _worker() -> None:
        try:
            for _ in range(200):
                slot.bind(impl_a)
                assert slot.require().ping() == "a"
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=_worker) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors


def test_assert_ports_wired_fails_closed_when_required_slot_unbound(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import runtime_wiring.bootstrap as bootstrap

    unbound_slot: PortSlot[_SamplePort] = PortSlot(
        "test.required.agent",
        required_for=frozenset({ProcessKind.AGENT}),
    )
    other_slot: PortSlot[_SamplePort] = PortSlot(
        "test.required.broker",
        required_for=frozenset({ProcessKind.BROKER}),
    )
    monkeypatch.setattr(bootstrap, "ALL_PORT_SLOTS", (unbound_slot, other_slot))

    assert missing_ports_for(ProcessKind.AGENT) == ("test.required.agent",)
    assert missing_ports_for(ProcessKind.GATEWAY) == ()

    with pytest.raises(UnwiredPortError, match="test.required.agent"):
        assert_ports_wired(ProcessKind.AGENT)

    unbound_slot.bind(_ImplA())
    assert_ports_wired(ProcessKind.AGENT)
    with pytest.raises(UnwiredPortError, match="test.required.broker"):
        assert_ports_wired(ProcessKind.BROKER)


def test_clear_all_port_slots_fixture_clears_and_restores(clear_all_port_slots: None) -> None:
    for kind in ProcessKind:
        wire_ports(kind)
        assert_ports_wired(kind)


@pytest.mark.parametrize(
    ("entry_module", "prepare_fn", "kind"),
    (
        ("strands_main", "_prepare_agent_process", ProcessKind.AGENT),
        ("assistant_cli", "_prepare_gateway_process", ProcessKind.GATEWAY),
        ("assistant_cli", "_prepare_adapter_host_process", ProcessKind.ADAPTER_HOST),
        ("assistant_cli", "_prepare_broker_process", ProcessKind.BROKER),
        ("assistant_cli", "_prepare_team_services_process", ProcessKind.TEAM_SERVICES),
        ("assistant_cli", "_prepare_authority_process", ProcessKind.AUTHORITY),
        ("assistant_cli", "_prepare_execution_controller_process", ProcessKind.EXECUTION_CONTROLLER),
        ("assistant_cli", "_prepare_upgrade_child_process", ProcessKind.UPGRADE_CHILD),
        ("assistant_cli", "_prepare_cli_process", ProcessKind.CLI),
        ("docker.launch_headless", "_prepare_launcher_process", ProcessKind.LAUNCHER),
        ("docker.run_bundle", "_prepare_bundle_launcher_process", ProcessKind.LAUNCHER),
        ("docker.message_hosts", "_prepare_message_hosts_launcher", ProcessKind.LAUNCHER),
    ),
)
def test_real_entry_point_prepare_wires_ports_in_fresh_interpreter_without_conftest(
    entry_module: str,
    prepare_fn: str,
    kind: ProcessKind,
) -> None:
    """Every real entry point's startup helper wires its ProcessKind without tests/conftest.py (C01, C08)."""
    probe = f"""
import importlib
import sys
from ua_kernel.ports.errors import ProcessKind
from runtime_wiring import assert_ports_wired

mod = importlib.import_module({entry_module!r})
getattr(mod, {prepare_fn!r})()
assert_ports_wired(ProcessKind({kind.value!r}))
assert "tests.conftest" not in sys.modules
"""
    completed = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr or completed.stdout
