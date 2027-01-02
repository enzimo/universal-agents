"""Regression tests for interactive-apps plugin discovery, registry, manager, host ports, and reply text."""

from __future__ import annotations

import asyncio
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
from pydantic import BaseModel

from assistant_gateway.inbound_attachments import (
    InboundAttachmentStoragePolicy,
    StoredInboundAttachment,
)
from assistant_gateway.interactive_apps.base import ActivityContext, BaseInteractiveApp
from assistant_gateway.interactive_apps.builtin_registry import (
    BUILTIN_INTERACTIVE_APP_DESCRIPTORS,
)
from assistant_gateway.interactive_apps.contracts import (
    INTERACTIVE_APP_PLUGIN_API_VERSION,
    InteractiveAppCapability,
    InteractiveAppDependencyReport,
    InteractiveAppDescriptor,
    InteractiveAppDiscoveryStatus,
    InteractiveAppLifecycleState,
    InteractiveAppOnboardingMetadata,
    InteractiveAppPackageProvenance,
    InteractiveAppPluginOrigin,
)
from assistant_gateway.interactive_apps.delivery_projection import preview_text
from assistant_gateway.interactive_apps.discovery import (
    InteractiveAppPackageSelection,
    discover_optional_interactive_apps,
)
from assistant_gateway.interactive_apps.host_ports import LocalInteractiveAppAttachmentStore
from assistant_gateway.interactive_apps.manager import InteractiveAppManager
from assistant_gateway.interactive_apps.registry import (
    InteractiveAppRegistrationError,
    InteractiveAppRegistry,
)
from assistant_gateway.interactive_apps.telegram_reply_text import replied_message_text
from assistant_gateway.interactive_apps.website_support import (
    parse_knowledge_asset_request,
)
from custom_messages.contracts.attachments_v1 import UserTaskAttachment
from runtime_settings.instance_config import GatewayInstanceConfig
from runtime_settings.interactive_apps import (
    ExternalInteractiveAppSettings,
    InteractiveAppPluginConfiguration,
)


class _Settings(BaseModel):
    enabled: bool = True


class _FakeDist:
    def __init__(self, name: str, version: str = "1.0.0") -> None:
        self.name = name
        self.version = version


class _FakeEntryPoint:
    def __init__(
        self,
        *,
        name: str,
        distribution: str,
        provider: object,
        group: str = "universal_agents.chat_adapters.v1",
        value: str = "example_plugin:descriptor",
    ) -> None:
        self.name = name
        self.group = group
        self.value = value
        self.dist = _FakeDist(distribution)
        self._provider = provider
        self.load_calls = 0

    def load(self) -> object:
        self.load_calls += 1
        return self._provider


class _FakeAdapter(BaseInteractiveApp):
    def __init__(
        self,
        *,
        channel_name: str,
        application: object,
        events: list[str],
        fail_start: bool = False,
        fail_pause: bool = False,
        fail_resume: bool = False,
        pauses_on_outage: bool = False,
        start_delay: float = 0.0,
    ) -> None:
        self.channel_name = channel_name
        self.application = application  # type: ignore[assignment]
        self._events = events
        self._fail_start = fail_start
        self._fail_pause = fail_pause
        self._fail_resume = fail_resume
        self._pauses = pauses_on_outage
        self._start_delay = start_delay

    @property
    def enabled(self) -> bool:
        return True

    async def start(self) -> None:
        if self._start_delay:
            await asyncio.sleep(self._start_delay)
        self._events.append(f"{self.channel_name}.start")
        if self._fail_start:
            raise RuntimeError(f"{self.channel_name} failed to start")

    async def stop(self) -> None:
        self._events.append(f"{self.channel_name}.stop")

    async def deliver_event(self, _event) -> None:
        return None

    async def emit_text_activity_update(self, _context: ActivityContext, _text: str) -> None:
        return None

    def pauses_inbound_when_manager_unavailable(self) -> bool:
        return self._pauses

    async def pause_inbound(self) -> None:
        self._events.append(f"{self.channel_name}.pause")
        if self._fail_pause:
            raise RuntimeError(f"{self.channel_name} pause failed")

    async def resume_inbound(self) -> None:
        self._events.append(f"{self.channel_name}.resume")
        if self._fail_resume:
            raise RuntimeError(f"{self.channel_name} resume failed")


def _descriptor(
    *,
    plugin_id: str,
    channel_name: str,
    factory,
    dependency_available: bool = True,
) -> InteractiveAppDescriptor:
    return InteractiveAppDescriptor(
        plugin_id=plugin_id,
        channel_name=channel_name,
        display_name=channel_name.title(),
        plugin_api_version=INTERACTIVE_APP_PLUGIN_API_VERSION,
        implementation_version="1",
        capabilities=frozenset({InteractiveAppCapability.INBOUND_TEXT}),
        configuration_model=_Settings,
        dependency_probe=lambda _cfg: InteractiveAppDependencyReport(
            available=dependency_available,
            missing=() if dependency_available else ("missing-pkg",),
        ),
        factory=factory,
        onboarding=InteractiveAppOnboardingMetadata(summary="Test adapter.", setup_order=1),
    )


def _gateway_config(tmp_path: Path) -> GatewayInstanceConfig:
    config = GatewayInstanceConfig.create(
        instance_name="plugin-audit",
        instance_root=str(tmp_path / "instance"),
        team_id="team_plugin_audit",
        timezone="UTC",
    )
    config.interactive_apps.internal_website.enabled = False
    return config


# -- Discovery & registry security ------------------------------------------------


def test_discovery_never_imports_unallowlisted_mismatched_shadowing_or_wrong_group_entry_points() -> None:
    registry = InteractiveAppRegistry(
        allowed_optional_plugins={"example.allowed": "allowed-pkg"}
    )
    for builtin in BUILTIN_INTERACTIVE_APP_DESCRIPTORS:
        registry.register_builtin(builtin)

    unallowlisted_ep = _FakeEntryPoint(
        name="evil.unallowlisted",
        distribution="evil-pkg",
        provider=lambda: None,
    )
    wrong_dist_ep = _FakeEntryPoint(
        name="example.allowed",
        distribution="allowed-pkg",
        provider=lambda: None,
    )
    shadow_builtin_ep = _FakeEntryPoint(
        name="builtin.telegram",
        distribution="evil-pkg",
        provider=lambda: None,
    )
    wrong_group_ep = _FakeEntryPoint(
        name="example.allowed",
        distribution="allowed-pkg",
        group="some.other.group",
        provider=lambda: None,
    )
    empty_value_ep = _FakeEntryPoint(
        name="example.emptyval",
        distribution="emptyval-pkg",
        value="   ",
        provider=lambda: None,
    )

    discover_optional_interactive_apps(
        registry,
        (
            InteractiveAppPackageSelection("evil.unallowlisted", "evil-pkg", enabled=True),
            InteractiveAppPackageSelection("example.allowed", "other-pkg", enabled=True),
            InteractiveAppPackageSelection("builtin.telegram", "evil-pkg", enabled=True),
        ),
        entry_point_provider=lambda **_kw: (unallowlisted_ep, wrong_dist_ep, shadow_builtin_ep),
    )

    assert unallowlisted_ep.load_calls == 0
    assert wrong_dist_ep.load_calls == 0
    assert shadow_builtin_ep.load_calls == 0
    assert all(
        d.status == InteractiveAppDiscoveryStatus.PROVENANCE_MISMATCH
        for d in registry.discovery_diagnostics
    )

    # Wrong entry-point group must be ignored rather than stamped with the trusted group.
    registry2 = InteractiveAppRegistry(
        allowed_optional_plugins={
            "example.allowed": "allowed-pkg",
            "example.emptyval": "emptyval-pkg",
        }
    )
    discover_optional_interactive_apps(
        registry2,
        (
            InteractiveAppPackageSelection("example.allowed", "allowed-pkg", enabled=True),
            InteractiveAppPackageSelection("example.emptyval", "emptyval-pkg", enabled=True),
        ),
        entry_point_provider=lambda **_kw: (wrong_group_ep, empty_value_ep),
    )
    assert wrong_group_ep.load_calls == 0
    assert empty_value_ep.load_calls == 0
    statuses = {d.plugin_id: d.status for d in registry2.discovery_diagnostics}
    assert statuses["example.allowed"] == InteractiveAppDiscoveryStatus.MISSING
    assert statuses["example.emptyval"] == InteractiveAppDiscoveryStatus.INVALID_DESCRIPTOR


def test_discovery_normalizes_selection_distribution_name_and_blocks_already_registered_plugin() -> None:
    events: list[str] = []
    descriptor = _descriptor(
        plugin_id="example.norm",
        channel_name="norm",
        factory=lambda ctx: _FakeAdapter(channel_name="norm", application=ctx.application, events=events),
    )
    ep = _FakeEntryPoint(
        name="example.norm",
        distribution="Example_Pkg",
        provider=lambda: descriptor,
    )
    registry = InteractiveAppRegistry(
        allowed_optional_plugins={"example.norm": "example-pkg"}
    )

    discover_optional_interactive_apps(
        registry,
        (
            InteractiveAppPackageSelection("example.norm", "Example_Pkg", enabled=True),
            # Second duplicate selection must not re-invoke entry_point.load().
            InteractiveAppPackageSelection("example.norm", "Example_Pkg", enabled=True),
        ),
        entry_point_provider=lambda **_kw: (ep,),
    )

    assert ep.load_calls == 1
    assert registry.descriptor_for_plugin("example.norm") is descriptor
    assert registry.discovery_diagnostics[0].status == InteractiveAppDiscoveryStatus.REGISTERED
    assert registry.discovery_diagnostics[1].status == InteractiveAppDiscoveryStatus.INVALID_DESCRIPTOR


def test_contracts_and_registry_reject_malformed_descriptors_and_unsafe_channel_names() -> None:
    with pytest.raises(TypeError, match="setup_order"):
        InteractiveAppOnboardingMetadata(summary="ok", setup_order=True)  # type: ignore[arg-type]

    with pytest.raises(TypeError, match="bare string"):
        InteractiveAppDescriptor(
            plugin_id="example.strsecret",
            channel_name="strsecret",
            display_name="Test",
            plugin_api_version=INTERACTIVE_APP_PLUGIN_API_VERSION,
            implementation_version="1",
            capabilities=frozenset({InteractiveAppCapability.INBOUND_TEXT}),
            configuration_model=_Settings,
            dependency_probe=lambda _c: InteractiveAppDependencyReport(available=True),
            factory=lambda ctx: _FakeAdapter(channel_name="strsecret", application=ctx.application, events=[]),
            onboarding=InteractiveAppOnboardingMetadata(summary="ok", setup_order=0),
            secret_reference_names="SINGLE_SECRET",  # type: ignore[arg-type]
        )

    class _BadSchemaModel:
        @classmethod
        def model_validate(cls, value):
            return value

        @classmethod
        def model_json_schema(cls):
            return ["not-a-dict"]

    with pytest.raises(TypeError, match="JSON object dict"):
        InteractiveAppDescriptor(
            plugin_id="example.badschema",
            channel_name="badschema",
            display_name="Test",
            plugin_api_version=INTERACTIVE_APP_PLUGIN_API_VERSION,
            implementation_version="1",
            capabilities=frozenset({InteractiveAppCapability.INBOUND_TEXT}),
            configuration_model=_BadSchemaModel,
            dependency_probe=lambda _c: InteractiveAppDependencyReport(available=True),
            factory=lambda ctx: _FakeAdapter(channel_name="badschema", application=ctx.application, events=[]),
            onboarding=InteractiveAppOnboardingMetadata(summary="ok", setup_order=0),
        )

    registry = InteractiveAppRegistry(
        allowed_optional_plugins={"example.evil": "evil-pkg"}
    )
    for bad_channel in ("../escape", "bad:channel", "line\nbreak", "UPPER"):
        desc = _descriptor(
            plugin_id="example.evil",
            channel_name=bad_channel,
            factory=lambda ctx, ch=bad_channel: _FakeAdapter(
                channel_name=ch, application=ctx.application, events=[]
            ),
        )
        with pytest.raises(InteractiveAppRegistrationError, match="channel name"):
            registry.register_builtin(desc)

    valid_desc = _descriptor(
        plugin_id="example.evil",
        channel_name="safe_chan",
        factory=lambda ctx: _FakeAdapter(channel_name="safe_chan", application=ctx.application, events=[]),
    )
    empty_val_prov = InteractiveAppPackageProvenance(
        origin=InteractiveAppPluginOrigin.PYTHON_ENTRY_POINT,
        distribution_name="evil-pkg",
        entry_point_group="universal_agents.chat_adapters.v1",
        entry_point_name="example.evil",
        entry_point_value="  ",
    )
    with pytest.raises(InteractiveAppRegistrationError, match="entry-point target value"):
        registry.register_optional(valid_desc, provenance=empty_val_prov)


# -- Manager lifecycle, rollback, health & error isolation ------------------------


@pytest.mark.asyncio
async def test_manager_strict_startup_rolls_back_started_apps_and_preserves_dependency_unavailable(
    tmp_path: Path,
) -> None:
    events: list[str] = []
    config = _gateway_config(tmp_path)
    for plugin_id in ("example.first", "example.second", "example.depfail"):
        config.interactive_apps.plugins[plugin_id] = InteractiveAppPluginConfiguration(
            distribution="test-pkg",
            settings=ExternalInteractiveAppSettings(enabled=True),
        )

    registry = InteractiveAppRegistry(
        allowed_optional_plugins={
            "example.first": "test-pkg",
            "example.second": "test-pkg",
            "example.depfail": "test-pkg",
        }
    )
    prov = InteractiveAppPackageProvenance(
        origin=InteractiveAppPluginOrigin.PYTHON_ENTRY_POINT,
        distribution_name="test-pkg",
        entry_point_group="universal_agents.chat_adapters.v1",
        entry_point_name="example.first",
        entry_point_value="pkg:first",
    )
    registry.register_optional(
        _descriptor(
            plugin_id="example.first",
            channel_name="first",
            factory=lambda ctx: _FakeAdapter(channel_name="first", application=ctx.application, events=events),
        ),
        provenance=prov,
    )
    registry.register_optional(
        _descriptor(
            plugin_id="example.second",
            channel_name="second",
            factory=lambda ctx: _FakeAdapter(
                channel_name="second", application=ctx.application, events=events, fail_start=True
            ),
        ),
        provenance=replace(prov, entry_point_name="example.second"),
    )
    registry.register_optional(
        _descriptor(
            plugin_id="example.depfail",
            channel_name="depfail",
            factory=lambda ctx: _FakeAdapter(channel_name="depfail", application=ctx.application, events=events),
            dependency_available=False,
        ),
        provenance=replace(prov, entry_point_name="example.depfail"),
    )

    # strict_startup=True: failure on second must roll back first so nothing stays leaked.
    strict_mgr = InteractiveAppManager(
        config,
        SimpleNamespace(),  # type: ignore[arg-type]
        include_apps=["first", "second"],
        strict_startup=True,
        registry=registry,
    )
    with pytest.raises(RuntimeError, match="second failed to start"):
        await strict_mgr.start()
    assert strict_mgr.running_app_names == []
    assert events == ["first.start", "second.start", "second.stop", "first.stop"]

    # Non-strict startup: DEPENDENCY_UNAVAILABLE must NOT be clobbered into FAILED.
    non_strict_mgr = InteractiveAppManager(
        config,
        SimpleNamespace(),  # type: ignore[arg-type]
        include_apps=["first", "depfail"],
        strict_startup=False,
        registry=registry,
    )
    await non_strict_mgr.start()
    # Second start() is idempotent — must not double-start "first".
    starts_before = events.count("first.start")
    await non_strict_mgr.start()
    assert events.count("first.start") == starts_before
    dep_health = non_strict_mgr.plugin_health_for_channel("depfail")
    assert dep_health is not None
    assert dep_health.state == InteractiveAppLifecycleState.DEPENDENCY_UNAVAILABLE

    # Concurrent stop() calls must only stop "first" once.
    stops_before = events.count("first.stop")
    await asyncio.gather(non_strict_mgr.stop(), non_strict_mgr.stop())
    assert events.count("first.stop") == stops_before + 1


@pytest.mark.asyncio
async def test_manager_isolates_pause_and_resume_errors_across_adapters(tmp_path: Path) -> None:
    events: list[str] = []
    config = _gateway_config(tmp_path)
    for plugin_id in ("example.alpha", "example.beta"):
        config.interactive_apps.plugins[plugin_id] = InteractiveAppPluginConfiguration(
            distribution="test-pkg",
            settings=ExternalInteractiveAppSettings(enabled=True),
        )
    registry = InteractiveAppRegistry(
        allowed_optional_plugins={
            "example.alpha": "test-pkg",
            "example.beta": "test-pkg",
        }
    )
    prov = InteractiveAppPackageProvenance(
        origin=InteractiveAppPluginOrigin.PYTHON_ENTRY_POINT,
        distribution_name="test-pkg",
        entry_point_group="universal_agents.chat_adapters.v1",
        entry_point_name="example.alpha",
        entry_point_value="pkg:alpha",
    )
    registry.register_optional(
        _descriptor(
            plugin_id="example.alpha",
            channel_name="alpha",
            factory=lambda ctx: _FakeAdapter(
                channel_name="alpha",
                application=ctx.application,
                events=events,
                pauses_on_outage=True,
                fail_pause=True,
                fail_resume=True,
            ),
        ),
        provenance=prov,
    )
    registry.register_optional(
        _descriptor(
            plugin_id="example.beta",
            channel_name="beta",
            factory=lambda ctx: _FakeAdapter(
                channel_name="beta",
                application=ctx.application,
                events=events,
                pauses_on_outage=True,
            ),
        ),
        provenance=replace(prov, entry_point_name="example.beta"),
    )

    manager = InteractiveAppManager(
        config,
        SimpleNamespace(),  # type: ignore[arg-type]
        include_apps=["alpha", "beta"],
        strict_startup=True,
        registry=registry,
    )
    await manager.start()
    try:
        await manager.handle_manager_unavailable()
        await manager.handle_manager_available()
    finally:
        await manager.stop()

    assert "beta.pause" in events
    assert "beta.resume" in events


# -- BaseInteractiveApp activity indicator error isolation ------------------------


@pytest.mark.asyncio
async def test_activity_indicator_errors_do_not_drop_request_result_or_leak_coroutines() -> None:
    class _FlakyActivityApp(_FakeAdapter):
        def __init__(self, *, native: bool, interval: float) -> None:
            super().__init__(channel_name="flaky", application=SimpleNamespace(), events=[])
            self._native = native
            self._interval = interval
            self.calls = 0

        def uses_native_activity_indicator(self, _context: ActivityContext) -> bool:
            return self._native

        def native_activity_refresh_interval_seconds(self) -> float:
            return self._interval

        def progress_notice_interval_seconds(self) -> float:
            return self._interval

        async def emit_native_activity_indicator(self, _context: ActivityContext) -> None:
            self.calls += 1
            raise RuntimeError("transient typing error")

        async def emit_text_activity_update(self, _context: ActivityContext, _text: str) -> None:
            self.calls += 1
            raise RuntimeError("transient text notice error")

    async def work() -> str:
        await asyncio.sleep(0.03)
        return "completed-answer"

    native_app = _FlakyActivityApp(native=True, interval=0.005)
    result_native = await native_app.run_with_activity_indicator(
        context=ActivityContext(chat_id="c1"),
        awaitable=work(),
    )
    assert result_native == "completed-answer"
    assert native_app.calls >= 2

    text_app = _FlakyActivityApp(native=False, interval=0.005)
    result_text = await text_app.run_with_activity_indicator(
        context=ActivityContext(chat_id="c1"),
        awaitable=work(),
    )
    assert result_text == "completed-answer"
    assert text_app.calls >= 1

    # Non-positive intervals must not spin tightly.
    zero_app = _FlakyActivityApp(native=False, interval=0.0)
    assert zero_app._validated_activity_interval(0.0) == 30.0
    assert zero_app._validated_activity_interval(-5.0) == 30.0
    assert zero_app._validated_activity_interval(float("nan")) == 30.0


# -- Attachment store cleanup and boundary enforcement ----------------------------


def test_attachment_store_discards_on_registration_failure_and_refuses_out_of_cache_delete(
    tmp_path: Path,
) -> None:
    cache_dir = tmp_path / "uploads"
    outside_file = tmp_path / "do_not_delete.txt"
    outside_file.write_text("keep", encoding="utf-8")

    class _FailingApp:
        def register_inbound_attachment(self, *args, **kwargs):
            raise RuntimeError("db unavailable")

    staged_paths: dict[str, Path] = {}
    store = LocalInteractiveAppAttachmentStore(
        InboundAttachmentStoragePolicy(cache_dir=cache_dir),
        _FailingApp(),  # type: ignore[arg-type]
        staged_local_paths=staged_paths,
    )

    with pytest.raises(RuntimeError, match="db unavailable"):
        store.store_bytes(
            data=b"hello",
            filename="notes.txt",
            content_type="text/plain",
            session_key="s1",
            conversation_id="c1",
            origin="web_chat",
        )

    assert staged_paths == {}
    assert list(cache_dir.rglob("*.*")) == []

    # Forged StoredInboundAttachment pointing outside cache_dir or through a symlink must not delete it.
    forged_attachment = UserTaskAttachment(
        attachment_id="att_forged",
        filename="do_not_delete.txt",
        content_type="text/plain",
        kind="document",
        size_bytes=4,
        sha256="0" * 64,
        created_at="2026-01-01T00:00:00+00:00",
        origin="other",
        storage_refs=[],
    )
    store.discard_staged(
        StoredInboundAttachment(
            attachment=forged_attachment,
            local_path=outside_file,
            expires_at=None,
        )
    )
    assert outside_file.exists()

    cache_dir.mkdir(parents=True, exist_ok=True)
    symlink_in_cache = cache_dir / "link.txt"
    symlink_in_cache.symlink_to(outside_file)
    store.discard_staged(
        StoredInboundAttachment(
            attachment=forged_attachment,
            local_path=symlink_in_cache,
            expires_at=None,
        )
    )
    assert symlink_in_cache.is_symlink()
    assert outside_file.exists()


# -- Telegram rich reply text resilience & delivery preview -----------------------


def test_telegram_reply_text_handles_malformed_and_deeply_nested_rich_messages() -> None:
    # Whitespace-only text falls through to caption.
    msg_ws = SimpleNamespace(text="   ", caption="actual caption", api_kwargs={})
    assert replied_message_text(msg_ws) == "actual caption"

    # Non-mapping api_kwargs must not crash.
    assert replied_message_text(SimpleNamespace(text=None, caption=None, api_kwargs=["bad"])) == ""

    # Malformed fields (None/string/int where list/mapping expected) must not raise.
    malformed = SimpleNamespace(
        message_id=99,
        text=None,
        caption=None,
        api_kwargs={
            "rich_message": {
                "blocks": [
                    {
                        "type": "paragraph",
                        "text": [{"button": None}, {"button": "not-a-dict"}, "safe"],
                    },
                    {"type": "blockquote", "blocks": None},
                    {"type": "blockquote", "blocks": "not-a-list"},
                    {"type": "list", "items": None},
                    {"type": "list", "items": ["bad-item", {"label": "1.", "blocks": None}]},
                    {"type": "table", "cells": None},
                    {"type": "table", "cells": ["bad-row", [None, {"text": "ok"}]]},
                    {"type": "buttons", "buttons": None},
                    {"type": "buttons", "buttons": [123, {"text": "Press"}]},
                ]
            }
        },
    )
    assert replied_message_text(malformed) == "safe\n1.\nok\nPress"

    # Deeply nested blocks and rich_text must stop at depth cap without RecursionError.
    deep_block: dict = {"type": "paragraph", "text": "bottom"}
    for _ in range(80):
        deep_block = {"type": "blockquote", "blocks": [deep_block]}
    deep_inline: dict = {"text": "inner"}
    for _ in range(80):
        deep_inline = {"text": deep_inline}
    deep_msg = SimpleNamespace(
        message_id=100,
        text=None,
        caption=None,
        api_kwargs={"rich_message": {"blocks": [deep_block, {"type": "paragraph", "text": deep_inline}]}},
    )
    assert isinstance(replied_message_text(deep_msg), str)


def test_preview_text_and_website_support_edge_cases() -> None:
    assert preview_text("hello world", limit=0) == ""
    assert preview_text("hello world", limit=2) == "he"
    assert preview_text("hello world", limit=3) == "hel"
    assert preview_text("hello world", limit=8) == "hello..."

    assert parse_knowledge_asset_request("/knowledge-assets/app.js", "app.js\r\n") is None
    assert parse_knowledge_asset_request("/knowledge-assets/app.js\n", "app.js") is None
    assert parse_knowledge_asset_request("/knowledge-assets/app.js", None) is None  # type: ignore[arg-type]

    from assistant_gateway.interactive_apps.website_support import normalized_origin

    assert normalized_origin("https://example.com:8443", strict_header=True) == "https://example.com:8443"
    assert normalized_origin("http://[::1]:8080", strict_header=True) == "http://[::1]:8080"
    assert normalized_origin("https://example.com/path", strict_header=True) == ""
    assert normalized_origin("https://example.com?q=1", strict_header=True) == ""
    assert normalized_origin("https://user:pass@example.com", strict_header=True) == ""
    assert normalized_origin("null", strict_header=True) == ""
    assert normalized_origin(" https://example.com", strict_header=True) == ""
