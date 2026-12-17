"""Shared test harness that runs the real Rust ``ua-telemetry`` binary.

Tests using this module never skip when the binary is missing and never resolve
the binary from ambient ``PATH``; build it with ``cargo build --locked -p ua-telemetry``.
"""

from __future__ import annotations

import asyncio
import json
import os
import signal
import socket
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Mapping

import aiohttp

from activity_collector.binary import (
    REPO_ROOT,
    UA_TELEMETRY_BIN_ENV,
    inject_collector_postgres_dsn,
)
from runtime_settings.instance_config import GatewayInstanceConfig
from runtime_hosting.manifest_rendering import (
    render_activity_collector_runtime_manifest,
    write_runtime_manifest,
)

ACTIVITY_COLLECTOR_HTTP_MAX_BODY_BYTES = 1_048_576
_BUILD_LOCK = threading.Lock()
_BUILT_TEST_BINARIES: dict[Path, Path] = {}


def resolve_cargo_target_directory() -> Path:
    """Return Cargo's active target directory, honoring CARGO_TARGET_DIR and cargo config (C75)."""

    metadata = subprocess.run(
        ["cargo", "metadata", "--no-deps", "--format-version", "1"],
        cwd=REPO_ROOT,
        text=True,
        capture_output=True,
        check=False,
    )
    if metadata.returncode != 0:
        raise RuntimeError(
            f"Failed to query cargo metadata (exit {metadata.returncode}):\n"
            f"{metadata.stderr}\n{metadata.stdout}"
        )
    parsed = json.loads(metadata.stdout)
    target_dir = str(parsed.get("target_directory") or "").strip()
    if not target_dir:
        raise RuntimeError("cargo metadata returned an empty target_directory.")
    return Path(target_dir).expanduser().resolve()


def _extract_built_executable(cargo_json_stdout: str) -> Path | None:
    executable: Path | None = None
    for raw_line in cargo_json_stdout.splitlines():
        line = raw_line.strip()
        if not line.startswith("{"):
            continue
        try:
            message = json.loads(line)
        except json.JSONDecodeError:
            continue
        if message.get("reason") != "compiler-artifact":
            continue
        target = message.get("target") or {}
        if target.get("name") == "ua-telemetry" and "bin" in (target.get("kind") or ()):
            raw_exec = message.get("executable")
            if isinstance(raw_exec, str) and raw_exec.strip():
                executable = Path(raw_exec).expanduser().resolve()
    return executable


def resolve_test_telemetry_binary() -> Path:
    """Resolve the test ``ua-telemetry`` binary without ambient PATH or stale binaries (C09(1), C65, C75).

    If ``UA_TELEMETRY_BIN`` is explicitly set, uses that executable directly (failing loudly if
    missing). Otherwise runs ``cargo build --locked -p ua-telemetry --message-format=json`` once
    per active Cargo target directory and returns the exact built executable path.
    """

    override = str(os.environ.get(UA_TELEMETRY_BIN_ENV) or "").strip()
    if override:
        candidate = Path(override).expanduser()
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return candidate.resolve()
        raise FileNotFoundError(
            f"{UA_TELEMETRY_BIN_ENV}={override!r} does not point to an executable ua-telemetry binary."
        )

    target_dir = resolve_cargo_target_directory()
    with _BUILD_LOCK:
        cached = _BUILT_TEST_BINARIES.get(target_dir)
        if cached is not None and cached.is_file():
            return cached
        build = subprocess.run(
            [
                "cargo",
                "build",
                "--locked",
                "-p",
                "ua-telemetry",
                "--message-format=json",
            ],
            cwd=REPO_ROOT,
            text=True,
            capture_output=True,
            check=False,
        )
        if build.returncode != 0:
            raise RuntimeError(
                f"Failed to build ua-telemetry for tests (exit {build.returncode}):\n"
                f"{build.stderr}\n{build.stdout}"
            )
        target = _extract_built_executable(build.stdout) or (
            target_dir / "debug" / "ua-telemetry"
        ).resolve()
        if not (target.is_file() and os.access(target, os.X_OK)):
            raise FileNotFoundError(f"Expected built binary at {target}")
        _BUILT_TEST_BINARIES[target_dir] = target
        return target


def pick_free_loopback_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def write_collector_manifest(
    config: GatewayInstanceConfig,
    *,
    manifest_path: Path | None = None,
) -> Path:
    manifest = render_activity_collector_runtime_manifest(config)
    target = manifest_path or (
        config.instance_root_path
        / "runtime"
        / "service-manifests"
        / "activity-collector.runtime-manifest.v1.json"
    )
    return write_runtime_manifest(manifest, target)


def build_collector_env(
    config: GatewayInstanceConfig,
    *,
    manifest_path: Path,
    extra_env: Mapping[str, str] | None = None,
) -> dict[str, str]:
    env = dict(os.environ)
    if extra_env:
        env.update(extra_env)
    env["UA_RUNTIME_MANIFEST"] = str(manifest_path)
    inject_collector_postgres_dsn(config, env, source_env=env)
    return env


def run_telemetry_command(
    args: list[str],
    *,
    env: Mapping[str, str] | None = None,
    timeout: float = 15.0,
) -> subprocess.CompletedProcess[str]:
    binary = resolve_test_telemetry_binary()
    proc_env = dict(os.environ)
    if env is not None:
        proc_env.update(env)
    return subprocess.run(
        [str(binary), *args],
        env=proc_env,
        text=True,
        capture_output=True,
        timeout=timeout,
        check=False,
    )


def run_telemetry_retention(
    config: GatewayInstanceConfig,
    *,
    dry_run: bool = False,
    manifest_path: Path | None = None,
    extra_env: Mapping[str, str] | None = None,
    timeout: float = 15.0,
) -> subprocess.CompletedProcess[str]:
    mpath = write_collector_manifest(config, manifest_path=manifest_path)
    env = build_collector_env(config, manifest_path=mpath, extra_env=extra_env)
    args = ["retention", "run", "--manifest", str(mpath)]
    if dry_run:
        args.append("--dry-run")
    return run_telemetry_command(args, env=env, timeout=timeout)


class RunningTelemetryCollector:
    """Async context manager running ``ua-telemetry serve`` on a free loopback port."""

    def __init__(
        self,
        config: GatewayInstanceConfig,
        *,
        extra_env: Mapping[str, str] | None = None,
        manifest_path: Path | None = None,
        startup_timeout: float = 10.0,
    ) -> None:
        self.config = config
        self.extra_env = dict(extra_env or {})
        self._explicit_manifest_path = manifest_path
        self.startup_timeout = startup_timeout
        self.port: int = 0
        self.base_url: str = ""
        self.manifest_path: Path | None = None
        self.process: subprocess.Popen[str] | None = None
        self.client: aiohttp.ClientSession | None = None

    async def __aenter__(self) -> "RunningTelemetryCollector":
        binary = resolve_test_telemetry_binary()
        self.port = pick_free_loopback_port()
        self.config.activity_collector.bind_host = "127.0.0.1"
        self.config.activity_collector.bind_port = self.port
        self.base_url = f"http://127.0.0.1:{self.port}"
        self.manifest_path = write_collector_manifest(
            self.config, manifest_path=self._explicit_manifest_path
        )
        env = build_collector_env(
            self.config,
            manifest_path=self.manifest_path,
            extra_env=self.extra_env,
        )
        self.process = subprocess.Popen(
            [str(binary), "serve"],
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        self.client = aiohttp.ClientSession(base_url=self.base_url)
        await self._wait_until_ready()
        return self

    async def _wait_until_ready(self) -> None:
        assert self.process is not None
        assert self.client is not None
        deadline = time.monotonic() + self.startup_timeout
        last_error: str = ""
        while time.monotonic() < deadline:
            if self.process.poll() is not None:
                stdout, stderr = self.process.communicate(timeout=2)
                raise RuntimeError(
                    f"ua-telemetry serve exited early with code {self.process.returncode}.\n"
                    f"stdout:\n{stdout}\nstderr:\n{stderr}"
                )
            try:
                async with self.client.get(
                    "/healthz", timeout=aiohttp.ClientTimeout(total=0.5)
                ) as resp:
                    if resp.status == 200:
                        return
                    last_error = f"HTTP {resp.status}"
            except Exception as exc:
                last_error = str(exc)
            await asyncio.sleep(0.05)
        await self.stop()
        raise RuntimeError(
            f"ua-telemetry serve did not become ready at {self.base_url}/healthz "
            f"within {self.startup_timeout}s (last error: {last_error})"
        )

    async def stop(self) -> None:
        if self.client is not None:
            await self.client.close()
            self.client = None
        if self.process is not None:
            proc = self.process
            self.process = None
            if proc.poll() is None:
                proc.send_signal(signal.SIGTERM)
                try:
                    await asyncio.to_thread(proc.wait, 5.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    await asyncio.to_thread(proc.wait, 5.0)
            if proc.stdout is not None:
                proc.stdout.close()
            if proc.stderr is not None:
                proc.stderr.close()

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        await self.stop()
