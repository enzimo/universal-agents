"""End-to-end verification of ua-telemetry analytics HTTP APIs, operator CLI, and assistant_cli telemetry (A4)."""

from __future__ import annotations

import json
import os
import sqlite3
import stat
import subprocess
from datetime import datetime, timedelta, timezone
from pathlib import Path

import aiohttp
import pytest
import yaml

import assistant_cli
from runtime_settings.instance_config import GatewayInstanceConfig
from custom_messages.contracts.activity_v1 import TaskActivityEvent
from custom_messages.enums import TaskActivityStage, TaskActivityType
from tests.telemetry_support import (
    RunningTelemetryCollector,
    run_telemetry_command,
    write_collector_manifest,
)


def _iso(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).isoformat()


def _make_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> GatewayInstanceConfig:
    monkeypatch.setenv("ACTIVITY_COLLECTOR_USER_TOKEN", "user-token")
    monkeypatch.setenv("ACTIVITY_COLLECTOR_ADMIN_TOKEN", "admin-token")
    monkeypatch.setenv("ACTIVITY_COLLECTOR_INGEST_TOKEN", "ingest-token")
    monkeypatch.setenv("ACTIVITY_COLLECTOR_AGENT_QUERY_TOKEN", "agent-query-token")
    config = GatewayInstanceConfig.create(
        instance_name="cli-telemetry-test",
        instance_root=str(tmp_path / "instance"),
        team_id="team_cli",
        timezone="UTC",
    )
    config.activity_collector.storage.sqlite.path = str(
        tmp_path / "instance" / "activity_collector.db"
    )
    config.state.storage.sqlite.path = str(tmp_path / "instance" / "manager_state.db")
    config.activity_collector.debug_preview_enabled = True
    return config


async def _seed_rich_dataset(collector: RunningTelemetryCollector, now: datetime) -> dict[str, str]:
    """Ingest realistic turns, multi-phase actions (incl. retries/unresolved/skill candidates),
    local OTLP traces, and a THINKING event through the real ua-telemetry HTTP ingest endpoints."""
    t0 = _iso(now - timedelta(minutes=20))
    t1 = _iso(now - timedelta(minutes=19))
    t2 = _iso(now - timedelta(minutes=18))
    t3 = _iso(now - timedelta(minutes=17))
    t4 = _iso(now - timedelta(minutes=16))

    ingest_headers = {
        "Authorization": "Bearer ingest-token",
        "Content-Type": "application/json",
    }
    trace_alice = "a1b2c3d4e5f60718293a4b5c6d7e8f01"
    trace_bob = "b1b2c3d4e5f60718293a4b5c6d7e8f02"

    turns_payload = {
        "turns": [
            {
                "turn_id": "turn_alice_1",
                "created_at": t0,
                "team_id": "team_cli",
                "owner_canonical_user_id": "alice",
                "visibility_scope": "person",
                "conversation_id": "conv_alice",
                "top_level_task_id": "root_alice_1",
                "task_id": "task_alice_1",
                "objective_id": "obj_alpha",
                "schedule_id": "sched_daily",
                "agent_id": "worker_research",
                "agent_name": "Researcher",
                "named_agent_type": "ResearchAgent",
                "provider": "anthropic",
                "model_id": "claude-sonnet-4",
                "usage_status": "observed",
                "input_tokens": 300,
                "output_tokens": 100,
                "total_tokens": 400,
                "cache_read_tokens": 60,
                "latency_ms": 420,
                "first_token_ms": 80,
                "cycle_count": 2,
                "tool_call_count": 2,
                "failover_occurred": False,
                "outcome": "completed",
                "trace_id": trace_alice,
            },
            {
                "turn_id": "turn_alice_2",
                "created_at": t1,
                "team_id": "team_cli",
                "owner_canonical_user_id": "alice",
                "visibility_scope": "person",
                "conversation_id": "conv_alice",
                "top_level_task_id": "root_alice_2",
                "task_id": "task_alice_2",
                "objective_id": "obj_beta",
                "schedule_id": "sched_weekly",
                "agent_id": "worker_code",
                "agent_name": "Coder",
                "named_agent_type": "CodeAgent",
                "provider": "openai",
                "model_id": "gpt-5",
                "usage_status": "partial",
                "input_tokens": 150,
                "total_tokens": 150,
                "latency_ms": 600,
                "first_token_ms": 110,
                "cycle_count": 1,
                "tool_call_count": 2,
                "failover_occurred": True,
                "failover_from_model": "anthropic/claude-sonnet-4",
                "failover_to_model": "openai/gpt-5",
                "failover_reason": "rate limit secret detail",
                "outcome": "completed",
                "trace_id": trace_alice,
            },
            {
                "turn_id": "turn_bob_missing",
                "created_at": t2,
                "team_id": "team_cli",
                "owner_canonical_user_id": "bob",
                "visibility_scope": "person",
                "conversation_id": "conv_bob",
                "top_level_task_id": "root_bob_1",
                "task_id": "task_bob_1",
                "objective_id": "obj_alpha",
                "agent_id": "worker_research",
                "agent_name": "Researcher",
                "named_agent_type": "ResearchAgent",
                "provider": "anthropic",
                "model_id": "claude-sonnet-4",
                "usage_status": "missing",
                "latency_ms": 250,
                "outcome": "completed",
                "trace_id": trace_bob,
            },
        ]
    }

    def _act(
        action_id: str,
        phase: str,
        ts: str,
        tool: str,
        *,
        task_id: str = "task_alice_1",
        root_id: str = "root_alice_1",
        owner: str | None = "alice",
        vis: str = "person",
        fp: str = "fp_default",
        dur: int | None = None,
        err: str | None = None,
        denial: str | None = None,
        preview: str | None = None,
        debug_preview: str | None = None,
        trace_id: str | None = None,
    ) -> dict:
        return {
            "action_id": action_id,
            "attempt_number": 1,
            "created_at": ts,
            "team_id": "team_cli",
            "agent_id": "worker_research",
            "agent_name": "Researcher",
            "named_agent_type": "ResearchAgent",
            "task_id": task_id,
            "top_level_task_id": root_id,
            "owner_canonical_user_id": owner,
            "visibility_scope": vis,
            "trace_id": trace_id or trace_alice,
            "tool_name": tool,
            "catalog_tool_id": f"fn:{tool}",
            "operation_name": "run",
            "phase": phase,
            "status": phase,
            "duration_ms": dur,
            "error_kind": err,
            "denial_reason": denial,
            "input_fingerprint": fp,
            "redacted_input_preview": preview,
            "debug_input_preview": debug_preview,
            "input_bytes": 32,
            "redaction_applied": False,
        }

    # Actions:
    # - act_fail_1 (failed) + act_retry_1 (completed retry with same task+tool+fp)
    # - act_fail_2 (second failure on same tool -> triggers repeated_tool_failures observation)
    # - act_deny_1 & act_deny_2 (denied -> triggers access_denial_hotspot)
    # - act_in_flight (started only -> unresolved now, unresolved_at_freeze after scope freeze)
    # - Skill candidate sequence: fetch_doc -> summarize_doc across two distinct tasks!
    actions_payload = {
        "actions": [
            _act("act_fail_1", "proposed", t0, "shell_exec", fp="fp_retry", preview="alice cmd"),
            _act("act_fail_1", "started", t0, "shell_exec", fp="fp_retry"),
            _act(
                "act_fail_1",
                "failed",
                t1,
                "shell_exec",
                fp="fp_retry",
                dur=210,
                err="TimeoutError",
                debug_preview="ALICE_4KB_DEBUG_PREVIEW",
            ),
            _act("act_retry_1", "started", t1, "shell_exec", fp="fp_retry"),
            _act("act_retry_1", "completed", t2, "shell_exec", fp="fp_retry", dur=110),
            _act("act_fail_2", "started", t2, "shell_exec", fp="fp_other"),
            _act("act_fail_2", "failed", t3, "shell_exec", fp="fp_other", dur=190, err="TimeoutError"),
            _act(
                "act_deny_1",
                "denied",
                t2,
                "secret_tool",
                owner="bob",
                task_id="task_bob_1",
                root_id="root_bob_1",
                denial="BOB_DENIAL_SECRET",
                preview="BOB_PRIVATE_PREVIEW",
                trace_id=trace_bob,
            ),
            _act(
                "act_deny_2",
                "denied",
                t3,
                "secret_tool",
                owner=None,
                vis="team",
                task_id="task_team_1",
                root_id="root_team_1",
                denial="TEAM_DENIAL_NOTE",
            ),
            # Unresolved action started before freeze (completed only AFTER scope freeze!)
            _act("act_in_flight", "started", t3, "slow_sync", fp="fp_sync"),
            # Skill candidate sequence: fetch_doc -> summarize_doc in task_alice_1 and task_alice_2
            _act("act_seq1_a", "completed", t0, "fetch_doc", task_id="task_alice_1", dur=50),
            _act("act_seq1_b", "completed", t1, "summarize_doc", task_id="task_alice_1", dur=60),
            _act(
                "act_seq2_a",
                "completed",
                t2,
                "fetch_doc",
                task_id="task_alice_2",
                root_id="root_alice_2",
                dur=55,
            ),
            _act(
                "act_seq2_b",
                "completed",
                t3,
                "summarize_doc",
                task_id="task_alice_2",
                root_id="root_alice_2",
                dur=65,
            ),
        ]
    }

    otlp_payload = {
        "resourceSpans": [
            {
                "resource": {
                    "attributes": [
                        {"key": "service.name", "value": {"stringValue": "ua-agent"}}
                    ]
                },
                "scopeSpans": [
                    {
                        "scope": {"name": "ua.strands"},
                        "spans": [
                            {
                                "traceId": trace_alice,
                                "spanId": "1111111111111111",
                                "name": "agent.turn",
                                "kind": 1,
                                "startTimeUnixNano": str(int((now - timedelta(minutes=20)).timestamp() * 1e9)),
                                "endTimeUnixNano": str(int((now - timedelta(minutes=19, seconds=59)).timestamp() * 1e9)),
                                "attributes": [
                                    {"key": "ua.team_id", "value": {"stringValue": "team_cli"}},
                                    {"key": "ua.owner_canonical_user_id", "value": {"stringValue": "alice"}},
                                    {"key": "ua.visibility_scope", "value": {"stringValue": "person"}},
                                    {"key": "ua.task_id", "value": {"stringValue": "task_alice_1"}},
                                    {"key": "ua.top_level_task_id", "value": {"stringValue": "root_alice_1"}},
                                    {"key": "ua.agent_id", "value": {"stringValue": "worker_research"}},
                                    {"key": "gen_ai.system", "value": {"stringValue": "anthropic"}},
                                ],
                                "status": {"code": 1},
                            },
                            {
                                "traceId": trace_alice,
                                "spanId": "2222222222222222",
                                "parentSpanId": "1111111111111111",
                                "name": "tool.shell_exec",
                                "kind": 1,
                                "startTimeUnixNano": str(int((now - timedelta(minutes=20)).timestamp() * 1e9) + 10_000_000),
                                "endTimeUnixNano": str(int((now - timedelta(minutes=20)).timestamp() * 1e9) + 220_000_000),
                                "attributes": [
                                    {"key": "gen_ai.tool.name", "value": {"stringValue": "shell_exec"}},
                                ],
                                "status": {"code": 2, "message": "TimeoutError"},
                            },
                        ],
                    }
                ],
            }
        ]
    }

    thinking_event = TaskActivityEvent(
        activity_event_id="evt-thinking-secret",
        created_at=t4,
        sequence=1,
        team_id="team_cli",
        manager_agent_id="manager-1",
        manager_name="Manager",
        top_level_task_id="root_alice_1",
        task_id="task_alice_1",
        agent_id="worker_research",
        agent_name="Researcher",
        named_agent_type="ResearchAgent",
        activity_type=TaskActivityType.THINKING,
        stage=TaskActivityStage.RUNNING,
        summary="PRIVATE_THINKING_LEAK_GUARD",
        user_visible=False,
        details={},
    )

    async with aiohttp.ClientSession() as session:
        async with session.post(
            f"{collector.base_url}/api/telemetry/turns/batch",
            headers=ingest_headers,
            json=turns_payload,
        ) as resp:
            assert resp.status == 202
            body = await resp.json()
            assert body["inserted"] == 3

        async with session.post(
            f"{collector.base_url}/api/telemetry/actions/batch",
            headers=ingest_headers,
            json=actions_payload,
        ) as resp:
            assert resp.status == 202
            body = await resp.json()
            assert body["inserted"] == 14

        async with session.post(
            f"{collector.base_url}/v1/traces",
            headers=ingest_headers,
            json=otlp_payload,
        ) as resp:
            assert resp.status == 200

        async with session.post(
            f"{collector.base_url}/api/activity/events",
            headers=ingest_headers,
            data=thinking_event.model_dump_json(),
        ) as resp:
            assert resp.status == 202

    return {"trace_alice": trace_alice, "trace_bob": trace_bob}


@pytest.mark.asyncio
async def test_telemetry_http_apis_cli_and_assistant_cli_wrapper_end_to_end(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _make_config(tmp_path, monkeypatch)
    now = datetime.now(timezone.utc)

    async with RunningTelemetryCollector(config) as collector:
        seeded = await _seed_rich_dataset(collector, now)
        trace_alice = seeded["trace_alice"]

        admin_headers = {"Authorization": "Bearer admin-token"}
        agent_headers = {"Authorization": "Bearer agent-query-token"}
        ingest_headers = {
            "Authorization": "Bearer ingest-token",
            "Content-Type": "application/json",
        }

        async with aiohttp.ClientSession() as session:
            # 1. Admin summary: exact raw tokens + explicit coverage (zero dollar pricing keys)
            async with session.get(
                f"{collector.base_url}/api/admin/telemetry/summary",
                headers=admin_headers,
            ) as resp:
                assert resp.status == 200
                summary = await resp.json()
            assert summary["counts"]["turns"] == 3
            assert summary["counts"]["actions"] == 10
            assert summary["counts"]["completed_actions"] == 5
            assert summary["counts"]["failed_actions"] == 2
            assert summary["counts"]["denied_actions"] == 2
            assert summary["counts"]["unresolved_actions"] == 1
            assert summary["counts"]["retried_actions"] == 1
            assert summary["counts"]["spans"] == 2
            assert summary["usage_totals"]["total_tokens"] == 550
            assert summary["usage_totals"]["observed_turns"] == 1
            assert summary["usage_totals"]["partial_turns"] == 1
            assert summary["usage_totals"]["missing_turns"] == 1
            assert summary["scope"]["retention_aged_out"] is False
            assert "cost" not in json.dumps(summary).lower()

            # 2. Correlated actions: retry detection & unresolved status & debug_preview opt-in
            async with session.get(
                f"{collector.base_url}/api/admin/telemetry/actions",
                headers=admin_headers,
            ) as resp:
                assert resp.status == 200
                actions_resp = await resp.json()
            by_id = {a["action_id"]: a for a in actions_resp["actions"]}
            assert by_id["act_retry_1"]["is_retry"] is True
            assert by_id["act_retry_1"]["retry_of_action_id"] == "act_fail_1"
            assert by_id["act_in_flight"]["final_status"] == "unresolved"
            assert "ALICE_4KB_DEBUG_PREVIEW" not in json.dumps(actions_resp)

            async with session.get(
                f"{collector.base_url}/api/admin/telemetry/actions?action_id=act_fail_1&include_debug=true",
                headers=admin_headers,
            ) as resp:
                assert resp.status == 200
                dbg_resp = await resp.json()
            assert len(dbg_resp["actions"]) == 1
            assert dbg_resp["actions"][0]["debug_input_preview"] == "ALICE_4KB_DEBUG_PREVIEW"

            # 3. Observations + skill candidates
            async with session.get(
                f"{collector.base_url}/api/admin/telemetry/observations",
                headers=admin_headers,
            ) as resp:
                assert resp.status == 200
                obs = await resp.json()
            obs_kinds = {o["kind"] for o in obs["observations"]}
            assert {
                "repeated_tool_failures",
                "access_denial_hotspot",
                "tool_retry_loop",
                "unresolved_actions",
                "model_failovers",
                "usage_coverage_gap",
            }.issubset(obs_kinds)
            assert any(
                c["tool_sequence"] == ["fetch_doc", "summarize_doc"]
                and c["distinct_tasks"] == 2
                for c in obs["skill_candidates"]
            )

            # 4. THINKING isolation on admin timeline
            async with session.get(
                f"{collector.base_url}/api/admin/telemetry/timeline",
                headers=admin_headers,
            ) as resp:
                assert resp.status == 200
                tl_text = await resp.text()
            assert "PRIVATE_THINKING_LEAK_GUARD" not in tl_text

            # 5. System-agent strict aggregate-only isolation
            async with session.get(
                f"{collector.base_url}/api/agent/telemetry/system/actions",
                headers=agent_headers,
            ) as resp:
                assert resp.status == 404
            async with session.get(
                f"{collector.base_url}/api/agent/telemetry/system/usage?group_by=task",
                headers=agent_headers,
            ) as resp:
                assert resp.status == 400
            async with session.get(
                f"{collector.base_url}/api/agent/telemetry/system/summary",
                headers=agent_headers,
            ) as resp:
                assert resp.status == 200
                sys_text = await resp.text()
            for secret in ("task_alice_1", "BOB_PRIVATE_PREVIEW", "BOB_DENIAL_SECRET", trace_alice):
                assert secret not in sys_text

            # 6. Create frozen watermarked scope via HTTP, then ingest post-freeze turn & completion
            async with session.post(
                f"{collector.base_url}/api/admin/telemetry/scopes",
                headers=admin_headers,
                json={"name": "incident-freeze", "description": "Snapshot before recovery"},
            ) as resp:
                assert resp.status == 201
                created_scope = await resp.json()
            scope_id = created_scope["scope_id"]
            freeze_seq = created_scope["through_sequence"]
            assert freeze_seq > 0

            post_ts = _iso(now - timedelta(minutes=1))
            async with session.post(
                f"{collector.base_url}/api/telemetry/turns/batch",
                headers=ingest_headers,
                json={
                    "turns": [
                        {
                            "turn_id": "turn_post_freeze",
                            "created_at": post_ts,
                            "team_id": "team_cli",
                            "owner_canonical_user_id": "alice",
                            "visibility_scope": "person",
                            "agent_id": "worker_research",
                            "provider": "openai",
                            "model_id": "gpt-5",
                            "usage_status": "observed",
                            "input_tokens": 900,
                            "output_tokens": 100,
                            "total_tokens": 1000,
                            "outcome": "completed",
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
                            "action_id": "act_in_flight",
                            "attempt_number": 1,
                            "created_at": post_ts,
                            "team_id": "team_cli",
                            "agent_id": "worker_research",
                            "task_id": "task_alice_1",
                            "top_level_task_id": "root_alice_1",
                            "owner_canonical_user_id": "alice",
                            "visibility_scope": "person",
                            "tool_name": "slow_sync",
                            "phase": "completed",
                            "status": "completed",
                            "duration_ms": 950,
                        }
                    ]
                },
            ) as resp:
                assert resp.status == 202

            # Frozen scope excludes post-freeze turn AND marks act_in_flight as unresolved_at_freeze!
            async with session.get(
                f"{collector.base_url}/api/admin/telemetry/summary?scope_id={scope_id}",
                headers=admin_headers,
            ) as resp:
                assert resp.status == 200
                frozen_sum = await resp.json()
            assert frozen_sum["counts"]["turns"] == 3
            assert frozen_sum["usage_totals"]["total_tokens"] == 550
            assert frozen_sum["scope"]["retention_aged_out"] is False

            async with session.get(
                f"{collector.base_url}/api/admin/telemetry/actions?scope_id={scope_id}&action_id=act_in_flight",
                headers=admin_headers,
            ) as resp:
                assert resp.status == 200
                frozen_act = await resp.json()
            assert frozen_act["actions"][0]["final_status"] == "unresolved_at_freeze"

            # Live query sees all 4 turns (1,550 tokens) and completed act_in_flight!
            async with session.get(
                f"{collector.base_url}/api/admin/telemetry/summary",
                headers=admin_headers,
            ) as resp:
                assert resp.status == 200
                live_sum = await resp.json()
            assert live_sum["counts"]["turns"] == 4
            assert live_sum["usage_totals"]["total_tokens"] == 1550

            # HTTP doctor uses fast quick_check
            async with session.get(
                f"{collector.base_url}/api/admin/telemetry/doctor",
                headers=admin_headers,
            ) as resp:
                assert resp.status == 200
                doc_http = await resp.json()
            assert doc_http["ok"] is True
            assert doc_http["sqlite"]["integrity_check_kind"] == "quick_check"

        # 7. Real `ua-telemetry` operator CLI against the live SQLite DB (NO HTTP tokens exported!)
        db_path = Path(config.activity_collector.storage.sqlite.path)
        manifest_path = write_collector_manifest(config)
        clean_env = {"PATH": os.environ.get("PATH", ""), "HOME": str(tmp_path)}

        # --manifest works read-only WITHOUT ACTIVITY_COLLECTOR_*_TOKEN env vars!
        res_manifest_sum = run_telemetry_command(
            ["summary", "--manifest", str(manifest_path), "--scope", scope_id, "--json"],
            env=clean_env,
        )
        assert res_manifest_sum.returncode == 0, res_manifest_sum.stderr
        cli_frozen = json.loads(res_manifest_sum.stdout)
        assert cli_frozen["counts"]["turns"] == 3
        assert cli_frozen["usage_totals"]["total_tokens"] == 550

        # Usage grouping across every brief.md dimension (model/provider/agent_type/agent/task/objective/schedule/day)
        for gb in ("model", "provider", "agent_type", "agent", "task", "objective", "schedule", "day"):
            res_usage = run_telemetry_command(
                ["usage", "--db", str(db_path), "--team", "team_cli", "--group-by", gb, "--json"],
                env=clean_env,
            )
            assert res_usage.returncode == 0, f"group-by {gb} failed: {res_usage.stderr}"
            u_data = json.loads(res_usage.stdout)
            assert u_data["group_by"] == gb
            assert u_data["totals"]["turn_count"] == 4
            assert u_data["totals"]["total_tokens"] == 1550

        # Human-readable (non-JSON) text output for summary, observations, traces, trace detail
        res_text = run_telemetry_command(
            ["trace", trace_alice, "--db", str(db_path), "--team", "team_cli"],
            env=clean_env,
        )
        assert res_text.returncode == 0, res_text.stderr
        assert "agent.turn" in res_text.stdout
        assert "tool.shell_exec" in res_text.stdout

        # CLI scope create / list / show
        res_sc = run_telemetry_command(
            ["scope", "create", "--name", "cli-snap", "--db", str(db_path), "--team", "team_cli", "--json"],
            env=clean_env,
        )
        assert res_sc.returncode == 0, res_sc.stderr
        cli_scope_id = json.loads(res_sc.stdout)["scope_id"]

        res_sl = run_telemetry_command(
            ["scope", "list", "--db", str(db_path), "--team", "team_cli", "--json"],
            env=clean_env,
        )
        assert res_sl.returncode == 0
        assert cli_scope_id in res_sl.stdout

        res_ss = run_telemetry_command(
            ["scope", "show", cli_scope_id, "--db", str(db_path), "--json"],
            env=clean_env,
        )
        assert res_ss.returncode == 0
        assert "cli-snap" in res_ss.stdout

        # CLI doctor --full runs full PRAGMA integrity_check
        res_doc = run_telemetry_command(
            ["doctor", "--db", str(db_path), "--full", "--json"],
            env=clean_env,
        )
        assert res_doc.returncode == 0, res_doc.stderr
        doc_cli = json.loads(res_doc.stdout)
        assert doc_cli["ok"] is True
        assert doc_cli["sqlite"]["integrity_check_kind"] == "integrity_check"
        assert doc_cli["counts"]["telemetry_turns"] == 4

        # CLI online SQLite backup while collector is STILL RUNNING -> mode 0600 & integrity verified!
        backup_path = tmp_path / "hot_backup.db"
        res_bak = run_telemetry_command(
            ["backup", str(backup_path), "--db", str(db_path), "--json"],
            env=clean_env,
        )
        assert res_bak.returncode == 0, res_bak.stderr
        assert backup_path.is_file()
        assert stat.S_IMODE(backup_path.stat().st_mode) == 0o600

        res_bak_doc = run_telemetry_command(
            ["doctor", "--db", str(backup_path), "--full", "--json"],
            env=clean_env,
        )
        assert res_bak_doc.returncode == 0
        assert json.loads(res_bak_doc.stdout)["counts"]["telemetry_turns"] == 4

    # 8. assistant_cli.py telemetry wrapper against a real instance_config.yaml
    cfg_path = tmp_path / "instance" / "instance_config.yaml"
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    cfg_path.write_text(
        yaml.safe_dump(config.model_dump(mode="json"), sort_keys=False),
        encoding="utf-8",
    )

    wrapper_sum = subprocess.run(
        [
            os.sys.executable,
            str(Path(__file__).resolve().parents[1] / "assistant_cli.py"),
            "telemetry",
            "--config",
            str(cfg_path),
            "summary",
            "--json",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert wrapper_sum.returncode == 0, wrapper_sum.stderr
    assert json.loads(wrapper_sum.stdout)["counts"]["turns"] == 4

    # Also test trailing --config placement (after subcommand) + backup via wrapper
    wrapper_bak_path = tmp_path / "wrapper_backup.db"
    wrapper_bak = subprocess.run(
        [
            os.sys.executable,
            str(Path(__file__).resolve().parents[1] / "assistant_cli.py"),
            "telemetry",
            "backup",
            str(wrapper_bak_path),
            "--config",
            str(cfg_path),
            "--json",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert wrapper_bak.returncode == 0, wrapper_bak.stderr
    assert wrapper_bak_path.is_file()


def test_cli_security_readonly_refusal_and_postgres_wrapper_no_cli_secrets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. CLI refuses secrets on command line
    res_secret = run_telemetry_command(
        ["summary", "--postgres-dsn", "postgres://user:supersecret@localhost/db"]
    )
    assert res_secret.returncode != 0
    assert "Refusing secret flag" in res_secret.stderr

    # 2. Read-only CLI refuses unupgraded 0.9 DB without mutating it
    legacy_db = tmp_path / "legacy.db"
    conn = sqlite3.connect(legacy_db)
    conn.execute("CREATE TABLE activity_events (activity_event_id TEXT PRIMARY KEY, created_at TEXT)")
    conn.commit()
    conn.close()

    res_legacy = run_telemetry_command(["summary", "--db", str(legacy_db), "--json"])
    assert res_legacy.returncode != 0
    conn = sqlite3.connect(legacy_db)
    tables = {
        r[0]
        for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
    }
    conn.close()
    assert tables == {"activity_events"}, "read-only CLI must never migrate or add tables"

    # 3. assistant_cli telemetry with PostgreSQL backend passes DSN ONLY in env, NEVER in argv!
    # Also verify C105: DSN present ONLY in --env team.env (absent from os.environ) is loaded
    # into child_env before inject_collector_postgres_dsn and subprocess.run.
    pg_dsn = "postgres://ua_user:TOP_SECRET_PG_PASS@db.internal:5432/ua_telemetry"
    monkeypatch.delenv("ACTIVITY_COLLECTOR_POSTGRES_DSN", raising=False)
    monkeypatch.delenv("ACTIVITY_COLLECTOR_POSTGRES_DSN_FILE", raising=False)
    monkeypatch.delenv("POSTGRES_DSN", raising=False)
    monkeypatch.delenv("POSTGRES_DSN_FILE", raising=False)
    config = GatewayInstanceConfig.create(
        instance_name="pg-wrapper-test",
        instance_root=str(tmp_path / "pg_inst"),
        team_id="team_pg",
        timezone="UTC",
    )
    config.activity_collector.storage.backend = "postgres"
    cfg_path = tmp_path / "pg_inst" / "instance_config.yaml"
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    cfg_path.write_text(
        yaml.safe_dump(config.model_dump(mode="json"), sort_keys=False),
        encoding="utf-8",
    )
    team_env = tmp_path / "pg_inst" / "team.env"
    team_env.write_text(f"ACTIVITY_COLLECTOR_POSTGRES_DSN={pg_dsn}\n", encoding="utf-8")

    captured: dict[str, object] = {}

    def _fake_run(cmd, *, env=None, check=False):
        captured["cmd"] = list(cmd)
        captured["env"] = dict(env or {})
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(subprocess, "run", _fake_run)
    try:
        rc = assistant_cli._run_telemetry_cli(
            str(cfg_path),
            env_path=str(team_env),
            telemetry_args=["summary", "--json"],
        )
    finally:
        monkeypatch.delenv("ACTIVITY_COLLECTOR_POSTGRES_DSN", raising=False)
    assert rc == 0
    cmd_args = captured["cmd"]
    assert isinstance(cmd_args, list)
    assert all("TOP_SECRET_PG_PASS" not in str(a) for a in cmd_args)
    assert "--backend" in cmd_args and "postgres" in cmd_args
    assert "--postgres-dsn-env" in cmd_args and "ACTIVITY_COLLECTOR_POSTGRES_DSN" in cmd_args
    assert captured["env"]["ACTIVITY_COLLECTOR_POSTGRES_DSN"] == pg_dsn  # type: ignore[index]


def test_f17_assistant_cli_telemetry_inserts_flags_before_double_dash_and_redirects_serve(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """F17: auto-injected flags go before `--`, and `telemetry serve` points to run-activity-collector."""
    import assistant_cli
    import yaml

    config = GatewayInstanceConfig.create(
        instance_name="cli-f17",
        instance_root=str(tmp_path / "inst"),
        team_id="team_f17",
        timezone="UTC",
    )
    cfg_path = tmp_path / "inst" / "instance_config.yaml"
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    cfg_path.write_text(
        yaml.safe_dump(config.model_dump(mode="json"), sort_keys=False),
        encoding="utf-8",
    )

    with pytest.raises(SystemExit) as exc_info:
        assistant_cli._run_telemetry_cli(str(cfg_path), telemetry_args=["serve"])
    assert "run-activity-collector" in str(exc_info.value)

    captured_cmd: list[str] = []

    def _fake_run(cmd, *, env=None, check=False):
        captured_cmd.extend(str(x) for x in cmd)
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(subprocess, "run", _fake_run)
    rc = assistant_cli._run_telemetry_cli(
        str(cfg_path),
        telemetry_args=["backup", "--", "-out.db"],
    )
    assert rc == 0
    sep_idx = captured_cmd.index("--")
    db_idx = captured_cmd.index("--db")
    state_idx = captured_cmd.index("--state-dir")
    assert db_idx < sep_idx
    assert state_idx < sep_idx
    assert captured_cmd[sep_idx + 1] == "-out.db"
