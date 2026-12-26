"""Regression tests for onboarding_web process lifecycle, provider auth, settings import, and assets."""

from __future__ import annotations

import asyncio
from io import BytesIO
import json
from pathlib import Path
import shutil
import subprocess
from urllib import error as urllib_error

import pytest

from assistant_gateway.onboarding_web import provider_process, provider_test, settings_import
from custom_agents.openai_codex_auth import OpenAICodexCredentials
from custom_agents.xai_oauth_auth import XAIOAuthCredentials
from model_providers import connection_test


@pytest.mark.asyncio
async def test_provider_checks_caller_cancellation_cancels_and_reaps_child(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    started = asyncio.Event()
    cleanup_release = asyncio.Event()
    child_terminated = False
    child_reaped = False

    class FakeProcess:
        pid = 424242
        returncode: int | None = None

        async def communicate(self, _payload: bytes) -> tuple[bytes, bytes]:
            started.set()
            await asyncio.sleep(60)
            return b"", b""

        def terminate(self) -> None:
            nonlocal child_terminated
            child_terminated = True

        def kill(self) -> None:
            self.returncode = -9

        async def wait(self) -> int:
            nonlocal child_reaped
            await cleanup_release.wait()
            self.returncode = -15
            child_reaped = True
            return -15

    async def fake_create_subprocess_exec(*_args: object, **_kwargs: object) -> FakeProcess:
        return FakeProcess()

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_create_subprocess_exec)

    checks = provider_process.ProviderChecks()
    caller = asyncio.create_task(
        checks.run(
            provider="OpenAI Compatible",
            endpoint="https://example.test/v1",
            token="test-token",
            model="test-model",
        )
    )
    await started.wait()
    assert len(checks._pending) == 1

    caller.cancel()
    await asyncio.sleep(0)
    # While the child is still being reaped, the slot remains accounted for so
    # disconnected callers cannot bypass MAX_ACTIVE_CHECKS or orphan children.
    assert child_terminated is True
    assert child_reaped is False
    assert len(checks._pending) == 1

    cleanup_release.set()
    with pytest.raises(asyncio.CancelledError):
        await caller

    assert child_reaped is True
    assert len(checks._pending) == 0


@pytest.mark.asyncio
async def test_provider_checks_enforces_max_active_checks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gate = asyncio.Event()
    running = 0
    all_started = asyncio.Event()

    async def slow_check(check: provider_process.ProviderCheck) -> provider_test.ProviderTestResult:
        nonlocal running
        running += 1
        if running >= provider_process.MAX_ACTIVE_CHECKS:
            all_started.set()
        await gate.wait()
        return provider_test.ProviderTestResult(ok=True, provider=check.provider, message="ok")

    monkeypatch.setattr(provider_process, "run_provider_check", slow_check)
    checks = provider_process.ProviderChecks()
    tasks = [
        asyncio.create_task(
            checks.run(
                provider="OpenAI Compatible",
                endpoint="https://example.test/v1",
                token="tok",
                model=f"model-{idx}",
            )
        )
        for idx in range(provider_process.MAX_ACTIVE_CHECKS)
    ]
    await all_started.wait()

    with pytest.raises(provider_process.ProviderChecksBusy):
        await checks.run(
            provider="OpenAI Compatible",
            endpoint="https://example.test/v1",
            token="tok",
            model="model-overflow",
        )

    gate.set()
    results = await asyncio.gather(*tasks)
    assert all(result.ok for result in results)
    assert len(checks._pending) == 0


@pytest.mark.asyncio
async def test_run_provider_check_rejects_oversized_payload_without_spawning(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    spawned = False

    async def fail_if_spawned(*_args: object, **_kwargs: object) -> object:
        nonlocal spawned
        spawned = True
        raise AssertionError("subprocess must not be spawned for oversized payloads")

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fail_if_spawned)
    oversized = provider_process.ProviderCheck(
        provider="OpenAI Compatible",
        endpoint="https://example.test/v1",
        token="x" * (provider_process.MAX_REQUEST_BYTES + 1024),
        model="test-model",
    )

    result = await provider_process.run_provider_check(oversized)
    assert result.ok is False
    assert "too large" in result.message.lower()
    assert spawned is False


def test_codex_sign_in_uses_instance_root_and_redacts_resolved_token_on_error(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    resolved_secret = "codex-server-only-oauth-secret-12345"
    seen_instance_root: list[object] = []

    def fake_resolve(
        raw_settings: dict[str, object],
        *,
        instance_root: str | Path | None = None,
    ) -> OpenAICodexCredentials:
        seen_instance_root.append(instance_root)
        return OpenAICodexCredentials(
            provider="openai-codex",
            base_url=str(raw_settings["base_url"]),
            api_key=resolved_secret,
            source="auth_store",
            auth_mode="chatgpt",
            default_headers={},
        )

    def fake_urlopen(request: object, timeout: float) -> object:
        del timeout
        body = json.dumps({"error": {"message": f"Rejected bearer {resolved_secret}"}}).encode("utf-8")
        raise urllib_error.HTTPError(
            url=getattr(request, "full_url", "https://chatgpt.com/backend-api/codex/responses"),
            code=401,
            msg="Unauthorized",
            hdrs={},  # type: ignore[arg-type]
            fp=BytesIO(body),
        )

    monkeypatch.delenv("OPENAI_CODEX_BASE_URL", raising=False)
    monkeypatch.setattr(provider_test, "resolve_openai_codex_credentials", fake_resolve)
    monkeypatch.setattr(connection_test.urllib_request, "urlopen", fake_urlopen)

    instance_dir = tmp_path / "instance-a"
    result = provider_test.test_provider_connection(
        provider="OpenAI Codex OAuth",
        endpoint="https://chatgpt.com/backend-api/codex",
        token="",
        model="gpt-5",
        instance_root=str(instance_dir),
    )

    assert seen_instance_root == [str(instance_dir)]
    assert result.ok is False
    assert resolved_secret not in result.message
    assert "[redacted]" in result.message


def test_xai_sign_in_redacts_resolved_token_on_error(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    resolved_secret = "xai-server-only-oauth-secret-98765"

    def fake_resolve(
        raw_settings: dict[str, object],
        *,
        instance_root: str | Path | None = None,
    ) -> XAIOAuthCredentials:
        del raw_settings, instance_root
        return XAIOAuthCredentials(
            provider="xai-oauth",
            base_url="https://api.x.ai/v1",
            api_key=resolved_secret,
            source="auth_store",
            auth_mode="oauth",
        )

    def fake_urlopen(request: object, timeout: float) -> object:
        del timeout
        body = json.dumps({"error": {"message": f"Invalid token {resolved_secret}"}}).encode("utf-8")
        raise urllib_error.HTTPError(
            url=getattr(request, "full_url", "https://api.x.ai/v1/responses"),
            code=401,
            msg="Unauthorized",
            hdrs={},  # type: ignore[arg-type]
            fp=BytesIO(body),
        )

    monkeypatch.setattr(provider_test, "resolve_xai_oauth_credentials", fake_resolve)
    monkeypatch.setattr(connection_test.urllib_request, "urlopen", fake_urlopen)

    result = provider_test.test_provider_connection(
        provider="xAI Grok OAuth",
        endpoint="https://api.x.ai/v1",
        token="",
        model="grok-4",
        instance_root=str(tmp_path / "instance-xai"),
    )

    assert result.ok is False
    assert resolved_secret not in result.message
    assert "[redacted]" in result.message


@pytest.mark.parametrize(
    "bad_endpoint",
    [
        "https://attacker.example/steal",
        "http://chatgpt.com/backend-api/codex",
        "https://user:pass@chatgpt.com/backend-api/codex",
        "https://evil-chatgpt.com/backend-api/codex",
    ],
)
def test_codex_sign_in_refuses_untrusted_endpoint_for_server_stored_token(
    monkeypatch: pytest.MonkeyPatch,
    bad_endpoint: str,
) -> None:
    resolve_called = False

    def fail_if_called(*_args: object, **_kwargs: object) -> OpenAICodexCredentials:
        nonlocal resolve_called
        resolve_called = True
        raise AssertionError("server credentials must not be resolved for an untrusted endpoint")

    monkeypatch.delenv("OPENAI_CODEX_BASE_URL", raising=False)
    monkeypatch.setattr(provider_test, "resolve_openai_codex_credentials", fail_if_called)

    result = provider_test.test_provider_connection(
        provider="OpenAI Codex OAuth",
        endpoint=bad_endpoint,
        token="",
        model="gpt-5",
    )

    assert result.ok is False
    assert resolve_called is False
    assert "chatgpt.com" in result.message or "embedded credentials" in result.message


@pytest.mark.parametrize(
    "malformed_endpoint",
    [
        "https://",
        "http://example.test:notaport/v1",
        "https://example.test/v1\r\nX-Injected: 1",
        "https://example.test/has space",
    ],
)
def test_provider_connection_rejects_malformed_endpoint_urls_cleanly(
    monkeypatch: pytest.MonkeyPatch,
    malformed_endpoint: str,
) -> None:
    def fail_if_network_called(*_args: object, **_kwargs: object) -> object:
        raise AssertionError("urlopen must not be called for malformed endpoints")

    monkeypatch.setattr(connection_test.urllib_request, "urlopen", fail_if_network_called)

    result = provider_test.test_provider_connection(
        provider="OpenAI Compatible",
        endpoint=malformed_endpoint,
        token="sk-test",
        model="test-model",
    )

    assert result.ok is False
    assert "API Base URL" in result.message


def test_settings_import_strips_secrets_and_non_mapping_nested_values() -> None:
    yaml_content = """
llm:
  provider: openai-codex
  model_id: gpt-5
  openai_codex:
    base_url: https://chatgpt.com/backend-api/codex
    access_token: secret-codex-access
    refresh_token: secret-codex-refresh
    model_discovery:
      enabled: true
      client_version: "1.2.3"
      api_key: secret-discovery-key
  xai_oauth:
    base_url: https://api.x.ai/v1
    access_token: secret-xai-access
    tokens:
      refresh_token: secret-xai-refresh
  failover:
    enabled: true
    switch_for:
      min_turns: 4
      secret_header: secret-switch-value
    demotion: "not-a-mapping-secret-dsn"
    fallbacks:
      - provider: openai
        model_id: gpt-4o
        api_key: secret-fallback-key
      - null
      - "invalid-entry"
security_layer:
  credential_state_backend:
    mode: files
    namespace: team_a
    api_token: secret-backend-token
  sealbox: "secret-sealbox-string"
activity_collector:
  bind_port: 8765
  storage: "postgresql://user:supersecret@db.internal/ua"
"""
    imported = settings_import.read_onboarding_import("instance_config.yaml", yaml_content)
    serialized = json.dumps(imported.values)

    for leaked in (
        "secret-codex-access",
        "secret-codex-refresh",
        "secret-discovery-key",
        "secret-xai-access",
        "secret-xai-refresh",
        "secret-switch-value",
        "not-a-mapping-secret-dsn",
        "secret-fallback-key",
        "secret-backend-token",
        "secret-sealbox-string",
        "supersecret",
    ):
        assert leaked not in serialized

    assert imported.values["openai_codex"] == {
        "base_url": "https://chatgpt.com/backend-api/codex",
        "model_discovery": {"enabled": True, "client_version": "1.2.3"},
    }
    assert imported.values["xai_oauth"] == {"base_url": "https://api.x.ai/v1"}
    assert imported.values["llm_failover"] == {
        "enabled": True,
        "switch_for": {"min_turns": 4},
        "fallbacks": [{"provider": "openai", "model_id": "gpt-4o"}],
    }
    assert imported.values["security_layer"] == {
        "credential_state_backend": {"mode": "files", "namespace": "team_a"},
    }
    assert imported.values["activity_collector"] == {"bind_port": 8765}


def test_settings_import_rejects_non_finite_floats_and_malformed_startup_agents() -> None:
    yaml_content = """
gateway:
  team_id: team_alpha
  startup_agents:
    - named_agent_type: coder
      count: true
      enabled: true
llm:
  context_window_tokens: .nan
  model_capabilities:
    litellm:
      bad-model:
        updated_at: 2026-01-01
embedding:
  provider: openai_compatible
  timeout_seconds: .inf
"""
    imported = settings_import.read_onboarding_import("instance_config.yaml", yaml_content)
    skipped_paths = {item.path: item.reason for item in imported.skipped}

    assert "startup_agents" not in imported.values
    assert skipped_paths["gateway.startup_agents"] == settings_import.REASON_INVALID
    assert "context_window_tokens" not in imported.values
    assert skipped_paths["llm.context_window_tokens"] == settings_import.REASON_INVALID
    assert "model_capabilities" not in imported.values
    assert skipped_paths["llm.model_capabilities"] == settings_import.REASON_INVALID
    assert imported.values["embedding"] == {"provider": "openai_compatible"}
    # All imported values remain strictly valid JSON (no NaN/Infinity/date objects).
    json.dumps(imported.values, allow_nan=False)


def test_onboarding_web_assets_audit_js_unit_tests() -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    result = subprocess.run(
        [
            node,
            "--test",
            str(Path(__file__).with_name("onboarding_web_assets_audit.test.mjs")),
            str(Path(__file__).with_name("web_ui_usability.test.mjs")),
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr
