"""Shared test harness that runs the real Rust ``ua-telemetry`` binary.

Tests using this module never skip when the binary is missing and never resolve
the binary from ambient ``PATH``; build it with ``cargo build --locked -p ua-telemetry``.
"""

from __future__ import annotations

import asyncio
import os
import signal
import socket
import subprocess
import time
from pathlib import Path
from typing import Any, Mapping

import aiohttp

from activity_collector.binary import (
    inject_collector_postgres_dsn,
    resolve_telemetry_binary,
)
from assistant_gateway.config import GatewayInstanceConfig
from runtime_hosting.manifest_rendering import (
    render_activity_collector_runtime_manifest,
)

ACTIVITY_COLLECTOR_HTTP_MAX_BODY_BYTES = 1_048_576


def resolve_test_telemetry_binary() -> Path:
    """Resolve the built ``ua-telemetry`` binary without ambient PATH lookup or skipping."""

    return resolve_telemetry_binary(allow_path_lookup=False)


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
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(manifest.model_dump_json(indent=2) + "\n", encoding="utf-8")
    return target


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
