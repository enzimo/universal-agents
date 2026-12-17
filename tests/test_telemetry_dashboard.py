"""End-to-end verification of upgraded /user and /admin telemetry web dashboards (A5)."""

from __future__ import annotations

import asyncio
import base64
import json
import re
import shutil
import subprocess
from datetime import datetime, timedelta, timezone
from pathlib import Path

import aiohttp
import pytest

from runtime_settings.instance_config import GatewayInstanceConfig
from custom_messages.contracts.activity_v1 import TaskActivityEvent
from custom_messages.enums import TaskActivityStage, TaskActivityType
from tests.telemetry_support import RunningTelemetryCollector


def _basic_auth(token: str) -> str:
    encoded = base64.b64encode(f"viewer:{token}".encode("utf-8")).decode("ascii")
    return f"Basic {encoded}"


def _make_dashboard_config(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    debug_preview_enabled: bool = False,
) -> GatewayInstanceConfig:
    monkeypatch.setenv("ACTIVITY_COLLECTOR_USER_TOKEN", "dash-user-secret")
    monkeypatch.setenv("ACTIVITY_COLLECTOR_ADMIN_TOKEN", "dash-admin-secret")
    monkeypatch.setenv("ACTIVITY_COLLECTOR_INGEST_TOKEN", "dash-ingest-secret")
    config = GatewayInstanceConfig.create(
        instance_name="dashboard-test",
        instance_root=str(tmp_path / "instance"),
        team_id="team_dash",
        timezone="UTC",
    )
    config.activity_collector.storage.sqlite.path = str(
        tmp_path / "instance" / "activity_collector.db"
    )
    config.state.storage.sqlite.path = str(tmp_path / "instance" / "manager_state.db")
    config.activity_collector.debug_preview_enabled = debug_preview_enabled
    return config


@pytest.mark.asyncio
async def test_upgraded_user_and_admin_dashboards_preserve_live_views_and_render_telemetry_safely(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _make_dashboard_config(tmp_path, monkeypatch, debug_preview_enabled=True)
    now = datetime.now(timezone.utc)
    ts = (now - timedelta(minutes=2)).isoformat()
    xss_payload = '<img src=x onerror="alert(1)">'
    trace_id = "f1e2d3c4b5a697887766554433221100"

    async with RunningTelemetryCollector(config) as collector:
        ingest_headers = {
            "Authorization": "Bearer dash-ingest-secret",
            "Content-Type": "application/json",
        }
        user_auth = {"Authorization": _basic_auth("dash-user-secret")}
        admin_auth = {"Authorization": _basic_auth("dash-admin-secret")}

        # Seed activity event, turn, correlated action (failed + preview), and OTLP trace
        ev = TaskActivityEvent(
            activity_event_id="evt-dash-1",
            created_at=ts,
            sequence=1,
            team_id="team_dash",
            manager_agent_id="mgr-1",
            manager_name="Lead Manager",
            top_level_task_id="root-dash-1",
            task_id="root-dash-1",
            objective_id="obj-dash-1",
            objective_title=f"Objective {xss_payload}",
            agent_id="worker-1",
            agent_name="Worker One",
            named_agent_type="ResearchAgent",
            activity_type=TaskActivityType.TOOL_PHASE,
            stage=TaskActivityStage.RUNNING,
            summary=f"Running search {xss_payload}",
            detail=f"Detail {xss_payload}",
            user_visible=True,
            trace_id=trace_id,
            details={},
        )
        async with aiohttp.ClientSession() as session:
            async with session.post(
                f"{collector.base_url}/api/activity/events",
                headers=ingest_headers,
                data=ev.model_dump_json(),
            ) as resp:
                assert resp.status == 202

            async with session.post(
                f"{collector.base_url}/api/telemetry/turns/batch",
                headers=ingest_headers,
                json={
                    "turns": [
                        {
                            "turn_id": "turn-dash-1",
                            "created_at": ts,
                            "team_id": "team_dash",
                            "owner_canonical_user_id": "alice",
                            "visibility_scope": "person",
                            "top_level_task_id": "root-dash-1",
                            "task_id": "root-dash-1",
                            "agent_id": "worker-1",
                            "agent_name": "Worker One",
                            "named_agent_type": "ResearchAgent",
                            "provider": "anthropic",
                            "model_id": "claude-sonnet-4",
                            "usage_status": "observed",
                            "input_tokens": 250,
                            "output_tokens": 75,
                            "total_tokens": 325,
                            "cache_read_tokens": 50,
                            "latency_ms": 380,
                            "first_token_ms": 70,
                            "outcome": "completed",
                            "trace_id": trace_id,
                        }
                    ]
                },
            ) as resp:
                assert resp.status == 202

            async with session.post(
                f"{collector.base_url}/api/telemetry/actions/batch",
                headers=ingest_headers,
                json={
                    "actions": [
                        {
                            "action_id": "act-dash-1",
                            "attempt_number": 1,
                            "created_at": ts,
                            "team_id": "team_dash",
                            "agent_id": "worker-1",
                            "agent_name": "Worker One",
                            "named_agent_type": "ResearchAgent",
                            "task_id": "root-dash-1",
                            "top_level_task_id": "root-dash-1",
                            "owner_canonical_user_id": "alice",
                            "visibility_scope": "person",
                            "trace_id": trace_id,
                            "tool_name": "web_search",
                            "operation_name": "query",
                            "phase": "failed",
                            "status": "failed",
                            "duration_ms": 410,
                            "error_kind": "TimeoutError",
                            "redacted_input_preview": f"ALICE_PRIVATE_PREVIEW {xss_payload}",
                            "debug_input_preview": "ALICE_ADMIN_DEBUG_4KB",
                            "redaction_applied": True,
                        }
                    ]
                },
            ) as resp:
                assert resp.status == 202

            async with session.post(
                f"{collector.base_url}/v1/traces",
                headers=ingest_headers,
                json={
                    "resourceSpans": [
                        {
                            "resource": {
                                "attributes": [
                                    {"key": "service.name", "value": {"stringValue": "ua-agent"}}
                                ]
                            },
                            "scopeSpans": [
                                {
                                    "scope": {"name": "ua.test"},
                                    "spans": [
                                        {
                                            "traceId": trace_id,
                                            "spanId": "aaaa1111bbbb2222",
                                            "name": f"agent.turn {xss_payload}",
                                            "kind": 1,
                                            "startTimeUnixNano": str(int((now - timedelta(minutes=2)).timestamp() * 1e9)),
                                            "endTimeUnixNano": str(int((now - timedelta(minutes=2)).timestamp() * 1e9) + 380_000_000),
                                            "attributes": [
                                                {"key": "ua.team_id", "value": {"stringValue": "team_dash"}},
                                                {"key": "ua.visibility_scope", "value": {"stringValue": "team"}},
                                            ],
                                            "status": {"code": 1},
                                        }
                                    ],
                                }
                            ],
                        }
                    ]
                },
            ) as resp:
                assert resp.status == 200

            # 1. Auth checks & security headers on /user and /admin
            async with session.get(f"{collector.base_url}/user") as resp:
                assert resp.status == 401
            async with session.get(f"{collector.base_url}/admin", headers=user_auth) as resp:
                assert resp.status == 401

            async with session.get(f"{collector.base_url}/user", headers=user_auth) as resp:
                assert resp.status == 200
                assert "text/html" in resp.headers.get("Content-Type", "")
                assert "object-src 'none'" in resp.headers.get("Content-Security-Policy", "")
                assert resp.headers.get("X-Content-Type-Options") == "nosniff"
                assert resp.headers.get("Cache-Control") == "no-store"
                user_html = await resp.text()

            async with session.get(f"{collector.base_url}/admin", headers=admin_auth) as resp:
                assert resp.status == 200
                assert "object-src 'none'" in resp.headers.get("Content-Security-Policy", "")
                admin_html = await resp.text()

            # 2. Zero tokens embedded in HTML; zero inline onclick/onerror handlers
            for html in (user_html, admin_html):
                for tok in ("dash-user-secret", "dash-admin-secret", "dash-ingest-secret"):
                    assert tok not in html
                assert "onclick=" not in html.lower()
                assert "onerror=" not in html.lower()
                assert "data:image/x-icon;base64," in html
                assert "function escapeHtml(" in html
                assert "ANALYTICS_COOLDOWN_MS" in html

            # 3. /user preserves all 5 live panels + adds analytics panels, excludes admin controls
            for marker in (
                "<title>Team Activity</title>",
                "Objectives",
                "<h2>Team</h2>",
                "<h2>Tasks In Progress</h2>",
                "<h2>Workers</h2>",
                "<h2>Recent Activity</h2>",
                "/api/user/team-summary",
                "/api/stream/user",
                "Token Usage &amp; Latency",
                "Tool Outcomes &amp; Correlated Actions",
                "Observations &amp; Skill Candidates",
                "Local Trace Waterfall",
                "/api/user/telemetry",
            ):
                assert marker in user_html, f"/user HTML missing {marker!r}"
            for admin_only in ("ctl-debug", "btn-doctor", "btn-freeze-scope", "/api/admin/telemetry"):
                assert admin_only not in user_html

            # 4. /admin preserves live panels + adds analytics, scopes, doctor, and debug checkbox
            for marker in (
                "<title>Team Admin</title>",
                "Objectives",
                "<h2>Recent Admin Activity</h2>",
                "<h2>Agents</h2>",
                "<h2>Tasks</h2>",
                "<h2>Health</h2>",
                "/api/admin/activity",
                "/api/stream/admin",
                "/api/admin/telemetry",
                "ctl-scope",
                "btn-freeze-scope",
                "btn-doctor",
                "ctl-debug",
                "Storage Doctor",
            ):
                assert marker in admin_html, f"/admin HTML missing {marker!r}"

            # 5. Verify every API endpoint fetched by /user and /admin dashboards works cleanly
            for path in (
                "/api/user/team-summary",
                "/api/user/telemetry/summary",
                "/api/user/telemetry/usage?group_by=model",
                "/api/user/telemetry/actions",
                "/api/user/telemetry/observations",
                "/api/user/telemetry/traces",
                f"/api/user/telemetry/traces/{trace_id}",
            ):
                async with session.get(f"{collector.base_url}{path}", headers=user_auth) as resp:
                    assert resp.status == 200, f"user dashboard endpoint {path} returned {resp.status}"
                    text = await resp.text()
                    assert "ALICE_PRIVATE_PREVIEW" not in text
                    assert "ALICE_ADMIN_DEBUG_4KB" not in text

            for path in (
                "/api/admin/activity",
                "/api/admin/agents",
                "/api/admin/tasks",
                "/api/admin/health",
                "/api/admin/telemetry/summary",
                "/api/admin/telemetry/usage?group_by=model",
                "/api/admin/telemetry/actions?include_debug=true",
                "/api/admin/telemetry/observations",
                "/api/admin/telemetry/traces",
                f"/api/admin/telemetry/traces/{trace_id}",
                "/api/admin/telemetry/scopes",
                "/api/admin/telemetry/doctor",
            ):
                async with session.get(f"{collector.base_url}{path}", headers=admin_auth) as resp:
                    assert resp.status == 200, f"admin dashboard endpoint {path} returned {resp.status}"
                    if "include_debug=true" in path:
                        text = await resp.text()
                        assert "ALICE_ADMIN_DEBUG_4KB" in text

            # 6. Verify SSE stream emits ready + live refresh on new non-THINKING activity event
            async with session.get(
                f"{collector.base_url}/api/stream/user", headers=user_auth
            ) as sse_resp:
                assert sse_resp.status == 200

                async def _read_next_data() -> dict:
                    async for raw_line in sse_resp.content:
                        line = raw_line.decode("utf-8", errors="replace").strip()
                        if line.startswith("data:"):
                            return json.loads(line[5:].strip())
                    raise AssertionError("SSE stream closed unexpectedly")

                first_frame = await asyncio.wait_for(_read_next_data(), timeout=5.0)
                assert first_frame["type"] == "ready"

                ev2 = ev.model_copy(
                    update={
                        "activity_event_id": "evt-dash-2",
                        "sequence": 2,
                        "summary": "Live update arrived",
                    }
                )
                async with session.post(
                    f"{collector.base_url}/api/activity/events",
                    headers=ingest_headers,
                    data=ev2.model_dump_json(),
                ) as post_resp:
                    assert post_resp.status == 202

                refresh_frame = await asyncio.wait_for(_read_next_data(), timeout=5.0)
                assert refresh_frame["type"] == "refresh"

            # 7. If Node.js is available, syntax-check the ENTIRE inline <script> of both /user
            #    and /admin pages AND execute escapeHtml / safeTraceLink against hostile inputs!
            node_bin = shutil.which("node")
            if node_bin:
                for label, page_html in (("user", user_html), ("admin", admin_html)):
                    m_script = re.search(r"<script>([\s\S]*?)</script>", page_html)
                    assert m_script, f"missing <script> block in {label} HTML"
                    script_src = m_script.group(1)
                    syntax_check = subprocess.run(
                        [node_bin, "--check"],
                        input=script_src,
                        capture_output=True,
                        text=True,
                        check=False,
                    )
                    assert (
                        syntax_check.returncode == 0
                    ), f"{label} dashboard JS syntax error: {syntax_check.stderr}"

                m_esc = re.search(
                    r"(function escapeHtml\(value\)\s*\{[\s\S]*?\n    \})", user_html
                )
                m_link = re.search(
                    r"(function safeTraceLink\(value\)\s*\{[\s\S]*?\n    \})", user_html
                )
                assert m_esc and m_link
                js_probe = f"""
const window = {{ location: {{ origin: "http://127.0.0.1:8788" }} }};
{m_esc.group(1)}
{m_link.group(1)}
const escaped = escapeHtml('<img src=x onerror="alert(1)">&\\x27');
if (escaped.includes('<') || escaped.includes('>') || !escaped.includes('&lt;img')) process.exit(2);
if (safeTraceLink('javascript:alert(1)') !== '') process.exit(3);
if (safeTraceLink('data:text/html,<script>alert(1)</script>') !== '') process.exit(4);
const okLink = safeTraceLink('https://otel.example/traces/abc?x=1&y="2"');
if (!okLink.includes('https://otel.example/traces/abc') || okLink.includes('"2"')) process.exit(5);
console.log("JS_XSS_ESCAPE_OK");
"""
                probe = subprocess.run(
                    [node_bin, "-e", js_probe],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                assert probe.returncode == 0, probe.stderr
                assert "JS_XSS_ESCAPE_OK" in probe.stdout


@pytest.mark.asyncio
async def test_admin_dashboard_hides_debug_checkbox_when_debug_preview_disabled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _make_dashboard_config(tmp_path, monkeypatch, debug_preview_enabled=False)
    async with RunningTelemetryCollector(config) as collector:
        admin_auth = {"Authorization": _basic_auth("dash-admin-secret")}
        async with aiohttp.ClientSession() as session:
            async with session.get(f"{collector.base_url}/admin", headers=admin_auth) as resp:
                assert resp.status == 200
                html = await resp.text()
        assert "ctl-debug" not in html
        assert "btn-doctor" in html
