"""End-to-end verification of scoped read-only agent telemetry tools (fn:telemetry, C04, C05, A6)."""

from __future__ import annotations

import json
import logging
import subprocess
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import aiohttp
import pytest

from access_catalog.catalog import load_catalog
from runtime_settings.instance_config import GatewayInstanceConfig
from custom_agents.activity_client import (
    ActivityCollectorClient,
    ActivityCollectorClientSettings,
)
from custom_messages.contracts.activity_v1 import TaskActivityEvent
from custom_messages.contracts.routing_v1 import GatewayContext, MessageMeta
from custom_messages.contracts.access_v2 import AccessLevel
from custom_messages.enums import RequesterType, TaskActivityStage, TaskActivityType
from custom_tools.providers import telemetry as telemetry_tools
from tests.task_work_support import acting_as, set_agent_ref
from tests.telemetry_support import RunningTelemetryCollector
from tests.cedar_test_support import CEDAR_BINARY


@contextmanager
def _bound_agent(agent: SimpleNamespace):
    set_agent_ref(agent)
    try:
        with acting_as(agent):
            yield
    finally:
        set_agent_ref(None)

ROOT = Path(__file__).resolve().parents[1]
CEDAR_BIN = CEDAR_BINARY


def _make_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> GatewayInstanceConfig:
    # C112: ensure ambient ACTIVITY_COLLECTOR_BASE_URL never masks agent attribute resolution.
    monkeypatch.delenv("ACTIVITY_COLLECTOR_BASE_URL", raising=False)
    monkeypatch.setenv("ACTIVITY_COLLECTOR_USER_TOKEN", "user-tok")
    monkeypatch.setenv("ACTIVITY_COLLECTOR_ADMIN_TOKEN", "admin-tok")
    monkeypatch.setenv("ACTIVITY_COLLECTOR_INGEST_TOKEN", "ingest-tok")
    monkeypatch.setenv("ACTIVITY_COLLECTOR_AGENT_QUERY_TOKEN", "acq-agent-tok")
    config = GatewayInstanceConfig.create(
        instance_name="agent-tools-test",
        instance_root=str(tmp_path / "instance"),
        team_id="team_tools",
        timezone="UTC",
    )
    config.activity_collector.storage.sqlite.path = str(
        tmp_path / "instance" / "activity_collector.db"
    )
    config.state.storage.sqlite.path = str(tmp_path / "instance" / "manager_state.db")
    config.activity_collector.debug_preview_enabled = True
    return config


def _fake_agent(
    *,
    base_url: str,
    named_agent_type: str = "TeamArchitect",
    access_role: str | None = None,
    meta: MessageMeta | None = None,
    token_override: str | None = None,
    url_source: str = "attribute",
) -> SimpleNamespace:
    """Mirror real StrandsAgent attributes (C112): ``activity_collector_base_url`` or ``_activity_client.settings.base_url``."""
    task_info = SimpleNamespace(meta=meta) if meta is not None else None
    tm = SimpleNamespace(
        get_task_info=lambda tid: task_info if tid == "task_active" else None
    )
    activity_collector_base_url: str | None = None
    activity_client: ActivityCollectorClient | None = None
    if url_source == "attribute":
        activity_collector_base_url = base_url
    elif url_source == "client":
        activity_client = ActivityCollectorClient(
            ActivityCollectorClientSettings(base_url=base_url),
            logger=logging.getLogger(__name__),
        )
    else:
        raise ValueError(f"Unsupported url_source: {url_source}")
    return SimpleNamespace(
        agent_id=f"agent_{named_agent_type}",
        team_id="team_tools",
        named_agent_type=named_agent_type,
        agent_type=named_agent_type,
        access_role=access_role,
        activity_collector_base_url=activity_collector_base_url,
        activity_client=activity_client,
        _activity_collector_agent_query_token=token_override,
        task_manager=tm,
        test_task_id="task_active" if meta is not None else None,
        current_task_id="task_active" if meta is not None else None,
        _current_task_meta=meta,
    )


def test_telemetry_tools_registered_in_access_catalog_and_cedar_validates() -> None:
    catalog = load_catalog()
    assert "fn:telemetry" in catalog.tools
    tool_def = catalog.tools["fn:telemetry"]
    assert set(tool_def.tool_sets) == {"team_lead_runtime", "system_duties"}
    assert "fn:telemetry" in catalog.on_request

    expected_fns = {
        "get_telemetry_summary",
        "get_telemetry_usage",
        "get_telemetry_observations",
        "search_telemetry_actions",
        "get_telemetry_timeline",
        "list_telemetry_traces",
        "get_telemetry_trace",
    }
    for fn_name in expected_fns:
        resolved = catalog.resolve_function(fn_name, {})
        assert resolved.tool_id == "fn:telemetry"
        assert resolved.level is AccessLevel.READ

    if CEDAR_BIN.is_file():
        res = subprocess.run(
            [
                str(CEDAR_BIN),
                "validate-access",
                "--policy",
                str(ROOT / "ua_definitions" / "access" / "cedar" / "policies.cedar"),
                "--schema",
                str(ROOT / "ua_definitions" / "access" / "cedar" / "schema.cedarschema"),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert res.returncode == 0, res.stderr


@pytest.mark.asyncio
async def test_agent_telemetry_tools_enforce_full_visibility_and_credential_isolation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _make_config(tmp_path, monkeypatch)
    now = datetime.now(timezone.utc)
    ts = (now - timedelta(minutes=5)).isoformat()
    trace_alice = "11111111111111111111111111111111"
    trace_bob = "22222222222222222222222222222222"
    trace_team = "33333333333333333333333333333333"
    trace_priv = "44444444444444444444444444444444"

    async with RunningTelemetryCollector(config) as collector:
        ingest_headers = {
            "Authorization": "Bearer ingest-tok",
            "Content-Type": "application/json",
        }
        async with aiohttp.ClientSession() as session:
            # Seed turns for alice, bob, team, private_unowned
            async with session.post(
                f"{collector.base_url}/api/telemetry/turns/batch",
                headers=ingest_headers,
                json={
                    "turns": [
                        {
                            "turn_id": "t_alice",
                            "created_at": ts,
                            "team_id": "team_tools",
                            "owner_canonical_user_id": "alice",
                            "visibility_scope": "person",
                            "top_level_task_id": "task_alice",
                            "task_id": "task_alice",
                            "agent_id": "worker_1",
                            "named_agent_type": "ResearchAgent",
                            "provider": "anthropic",
                            "model_id": "claude-sonnet-4",
                            "usage_status": "observed",
                            "input_tokens": 100,
                            "output_tokens": 50,
                            "total_tokens": 150,
                            "latency_ms": 200,
                            "outcome": "completed",
                            "trace_id": trace_alice,
                        },
                        {
                            "turn_id": "t_bob",
                            "created_at": ts,
                            "team_id": "team_tools",
                            "owner_canonical_user_id": "bob",
                            "visibility_scope": "person",
                            "top_level_task_id": "task_bob",
                            "task_id": "task_bob",
                            "agent_id": "worker_1",
                            "named_agent_type": "ResearchAgent",
                            "provider": "anthropic",
                            "model_id": "claude-sonnet-4",
                            "usage_status": "observed",
                            "input_tokens": 300,
                            "output_tokens": 100,
                            "total_tokens": 400,
                            "latency_ms": 220,
                            "outcome": "completed",
                            "trace_id": trace_bob,
                        },
                        {
                            "turn_id": "t_team",
                            "created_at": ts,
                            "team_id": "team_tools",
                            "visibility_scope": "team",
                            "top_level_task_id": "task_team",
                            "task_id": "task_team",
                            "agent_id": "worker_2",
                            "named_agent_type": "OpsAgent",
                            "provider": "openai",
                            "model_id": "gpt-5",
                            "usage_status": "observed",
                            "input_tokens": 50,
                            "output_tokens": 50,
                            "total_tokens": 100,
                            "latency_ms": 180,
                            "outcome": "completed",
                            "trace_id": trace_team,
                        },
                        {
                            "turn_id": "t_priv",
                            "created_at": ts,
                            "team_id": "team_tools",
                            "visibility_scope": "private_unowned",
                            "top_level_task_id": "task_priv",
                            "task_id": "task_priv",
                            "agent_id": "worker_3",
                            "provider": "openai",
                            "model_id": "gpt-5",
                            "usage_status": "observed",
                            "input_tokens": 999,
                            "output_tokens": 1,
                            "total_tokens": 1000,
                            "outcome": "completed",
                            "trace_id": trace_priv,
                        },
                    ]
                },
            ) as resp:
                assert resp.status == 202

            # Seed actions for alice, bob, team, private_unowned
            async with session.post(
                f"{collector.base_url}/api/telemetry/actions/batch",
                headers=ingest_headers,
                json={
                    "actions": [
                        {
                            "action_id": "act_alice",
                            "attempt_number": 1,
                            "created_at": ts,
                            "team_id": "team_tools",
                            "agent_id": "worker_1",
                            "named_agent_type": "ResearchAgent",
                            "task_id": "task_alice",
                            "top_level_task_id": "task_alice",
                            "owner_canonical_user_id": "alice",
                            "visibility_scope": "person",
                            "trace_id": trace_alice,
                            "tool_name": "web_search",
                            "phase": "completed",
                            "status": "completed",
                            "duration_ms": 120,
                            "redacted_input_preview": "ALICE_PRIVATE_PREVIEW",
                            "debug_input_preview": "ALICE_DEBUG_4KB",
                        },
                        {
                            "action_id": "act_bob",
                            "attempt_number": 1,
                            "created_at": ts,
                            "team_id": "team_tools",
                            "agent_id": "worker_1",
                            "named_agent_type": "ResearchAgent",
                            "task_id": "task_bob",
                            "top_level_task_id": "task_bob",
                            "owner_canonical_user_id": "bob",
                            "visibility_scope": "person",
                            "trace_id": trace_bob,
                            "tool_name": "web_search",
                            "phase": "denied",
                            "status": "denied",
                            "denial_reason": "BOB_DENIAL_SECRET",
                            "redacted_input_preview": "BOB_PRIVATE_PREVIEW",
                        },
                        {
                            "action_id": "act_team",
                            "attempt_number": 1,
                            "created_at": ts,
                            "team_id": "team_tools",
                            "agent_id": "worker_2",
                            "named_agent_type": "OpsAgent",
                            "task_id": "task_team",
                            "top_level_task_id": "task_team",
                            "visibility_scope": "team",
                            "trace_id": trace_team,
                            "tool_name": "health_ping",
                            "phase": "failed",
                            "status": "failed",
                            "error_kind": "TimeoutError",
                            "redacted_input_preview": "TEAM_PREVIEW_HIDDEN",
                        },
                        {
                            "action_id": "act_priv",
                            "attempt_number": 1,
                            "created_at": ts,
                            "team_id": "team_tools",
                            "agent_id": "worker_3",
                            "task_id": "task_priv",
                            "top_level_task_id": "task_priv",
                            "visibility_scope": "private_unowned",
                            "trace_id": trace_priv,
                            "tool_name": "secret_op",
                            "phase": "completed",
                            "status": "completed",
                            "redacted_input_preview": "UNVERIFIED_SECRET",
                        },
                    ]
                },
            ) as resp:
                assert resp.status == 202

            # Seed OTLP traces for alice, bob, team, and private_unowned
            start_ns = str(int((now - timedelta(minutes=5)).timestamp() * 1e9))
            end_ns = str(int((now - timedelta(minutes=5)).timestamp() * 1e9) + 150_000_000)

            def _span(tr: str, sp: str, vis: str, owner: str | None, msg: str) -> dict:
                attrs = [
                    {"key": "ua.team_id", "value": {"stringValue": "team_tools"}},
                    {"key": "ua.visibility_scope", "value": {"stringValue": vis}},
                ]
                if owner:
                    attrs.append(
                        {"key": "ua.owner_canonical_user_id", "value": {"stringValue": owner}}
                    )
                return {
                    "traceId": tr,
                    "spanId": sp,
                    "name": f"span_{sp}",
                    "kind": 1,
                    "startTimeUnixNano": start_ns,
                    "endTimeUnixNano": end_ns,
                    "attributes": attrs,
                    "status": {"code": 2, "message": msg},
                }

            async with session.post(
                f"{collector.base_url}/v1/traces",
                headers=ingest_headers,
                json={
                    "resourceSpans": [
                        {
                            "resource": {
                                "attributes": [
                                    {"key": "service.name", "value": {"stringValue": "ua"}}
                                ]
                            },
                            "scopeSpans": [
                                {
                                    "scope": {"name": "ua.test"},
                                    "spans": [
                                        _span(trace_alice, "aaaa000000000001", "person", "alice", "alice status"),
                                        _span(trace_bob, "bbbb000000000002", "person", "bob", "bob secret status"),
                                        _span(trace_team, "cccc000000000003", "team", None, "team status stripped"),
                                        _span(trace_priv, "dddd000000000004", "private_unowned", None, "priv secret"),
                                    ],
                                }
                            ],
                        }
                    ]
                },
            ) as resp:
                assert resp.status == 200

            # Seed activity events for alice, bob, team, and THINKING
            for ev_id, task_id, atype, summary in (
                ("ev_alice", "task_alice", TaskActivityType.COMPLETED, "ALICE_TIMELINE_NOTE"),
                ("ev_bob", "task_bob", TaskActivityType.COMPLETED, "BOB_TIMELINE_NOTE"),
                ("ev_team", "task_team", TaskActivityType.COMPLETED, "TEAM_ACTIVITY_SUMMARY"),
                ("ev_think", "task_alice", TaskActivityType.THINKING, "PRIVATE_THINKING_SECRET"),
            ):
                ev = TaskActivityEvent(
                    activity_event_id=ev_id,
                    created_at=ts,
                    sequence=1,
                    team_id="team_tools",
                    manager_agent_id="mgr-1",
                    manager_name="Lead",
                    top_level_task_id=task_id,
                    task_id=task_id,
                    agent_id="worker_1",
                    agent_name="Worker",
                    named_agent_type="ResearchAgent",
                    activity_type=atype,
                    stage=TaskActivityStage.COMPLETED,
                    summary=summary,
                    user_visible=True,
                    details={},
                )
                async with session.post(
                    f"{collector.base_url}/api/activity/events",
                    headers=ingest_headers,
                    data=ev.model_dump_json(),
                ) as resp:
                    assert resp.status == 202

        # ------------------------------------------------------------------
        # 1. Verified Person `alice` (TeamArchitect): sees Alice + team categorical ONLY
        #    Exercises real StrandsAgent.activity_collector_base_url (C112).
        # ------------------------------------------------------------------
        alice_agent = _fake_agent(
            base_url=collector.base_url,
            named_agent_type="TeamArchitect",
            url_source="attribute",
        )
        with (
            _bound_agent(alice_agent),
            patch.object(telemetry_tools, "verified_person_id", return_value="alice"),
        ):
            sum_alice = json.loads(await telemetry_tools.get_telemetry_summary())
            assert sum_alice["counts"]["turns"] == 2  # alice + team (NO bob, NO priv)
            assert sum_alice["usage_totals"]["total_tokens"] == 250

            act_alice_raw = await telemetry_tools.search_telemetry_actions()
            assert "ALICE_PRIVATE_PREVIEW" in act_alice_raw
            assert "act_team" in act_alice_raw
            for forbidden in (
                "ALICE_DEBUG_4KB",
                "act_bob",
                "BOB_PRIVATE_PREVIEW",
                "BOB_DENIAL_SECRET",
                "TEAM_PREVIEW_HIDDEN",
                "act_priv",
                "UNVERIFIED_SECRET",
            ):
                assert forbidden not in act_alice_raw

            tl_alice_raw = await telemetry_tools.get_telemetry_timeline()
            assert "ALICE_TIMELINE_NOTE" in tl_alice_raw
            for forbidden in ("BOB_TIMELINE_NOTE", "TEAM_ACTIVITY_SUMMARY", "PRIVATE_THINKING_SECRET"):
                assert forbidden not in tl_alice_raw

            tr_list_alice = json.loads(await telemetry_tools.list_telemetry_traces())
            trace_ids = {t["trace_id"] for t in tr_list_alice["traces"]}
            assert trace_alice in trace_ids
            assert trace_team in trace_ids
            assert trace_bob not in trace_ids
            assert trace_priv not in trace_ids

            # Bob's trace returns 404; team trace strips status_message
            bob_tr = json.loads(await telemetry_tools.get_telemetry_trace(trace_bob))
            assert bob_tr.get("status") == 404
            team_tr_raw = await telemetry_tools.get_telemetry_trace(trace_team)
            assert "team status stripped" not in team_tr_raw

        # ------------------------------------------------------------------
        # 1b. Real StrandsAgent._activity_client.settings.base_url fallback (C112)
        # ------------------------------------------------------------------
        alice_client_agent = _fake_agent(
            base_url=collector.base_url,
            named_agent_type="TeamArchitect",
            url_source="client",
        )
        with (
            _bound_agent(alice_client_agent),
            patch.object(telemetry_tools, "verified_person_id", return_value="alice"),
        ):
            sum_via_client = json.loads(await telemetry_tools.get_telemetry_summary())
            assert sum_via_client["counts"]["turns"] == 2
            assert sum_via_client["usage_totals"]["total_tokens"] == 250

        # ------------------------------------------------------------------
        # 2. InternalImprovementAgent (System maintenance): aggregates ONLY, NEVER person previews/rows
        # ------------------------------------------------------------------
        sys_agent = _fake_agent(
            base_url=collector.base_url,
            named_agent_type="InternalImprovementAgent",
            access_role="system",
            url_source="client",
        )
        # Even if verified_person_id returned a person, InternalImprovementAgent stays locked to /system/*
        with (
            _bound_agent(sys_agent),
            patch.object(telemetry_tools, "verified_person_id", return_value="alice"),
        ):
            sys_sum_raw = await telemetry_tools.get_telemetry_summary()
            sys_sum = json.loads(sys_sum_raw)
            assert sys_sum["counts"]["turns"] == 3  # alice + bob + team (NO priv)
            assert sys_sum["usage_totals"]["total_tokens"] == 650

            for allowed_gb in ("model", "provider", "agent_type", "day"):
                res_u = json.loads(await telemetry_tools.get_telemetry_usage(group_by=allowed_gb))
                assert res_u["group_by"] == allowed_gb
                assert "error" not in res_u

            for denied_gb in ("task", "agent", "objective", "schedule"):
                res_bad = json.loads(await telemetry_tools.get_telemetry_usage(group_by=denied_gb))
                assert "error" in res_bad

            sys_obs_raw = await telemetry_tools.get_telemetry_observations()
            for payload in (sys_sum_raw, sys_obs_raw):
                for forbidden in (
                    "ALICE_PRIVATE_PREVIEW",
                    "ALICE_DEBUG_4KB",
                    "BOB_PRIVATE_PREVIEW",
                    "BOB_DENIAL_SECRET",
                    "TEAM_PREVIEW_HIDDEN",
                    "UNVERIFIED_SECRET",
                    "PRIVATE_THINKING_SECRET",
                    "task_alice",
                    "task_bob",
                    "act_alice",
                    "act_bob",
                    trace_alice,
                    trace_bob,
                ):
                    assert forbidden not in payload

            # Row-level tools refused on System maintenance agent
            for call_result in (
                await telemetry_tools.search_telemetry_actions(),
                await telemetry_tools.get_telemetry_timeline(),
                await telemetry_tools.list_telemetry_traces(),
                await telemetry_tools.get_telemetry_trace(trace_alice),
            ):
                parsed = json.loads(call_result)
                assert "error" in parsed
                assert "not available to system maintenance runs" in parsed["error"]

        # ------------------------------------------------------------------
        # 3. Unverified person claim -> FAILS CLOSED (never falls back to system!)
        # ------------------------------------------------------------------
        spoofed_meta = MessageMeta(
            requester_type=RequesterType.USER_REQUESTER,
            gateway_context=GatewayContext(canonical_user_id="alice"),
        )
        unverified_agent = _fake_agent(
            base_url=collector.base_url,
            named_agent_type="TeamArchitect",
            meta=spoofed_meta,
        )
        with (
            _bound_agent(unverified_agent),
            patch.object(telemetry_tools, "verified_person_id", return_value=None),
        ):
            res_unv = json.loads(await telemetry_tools.get_telemetry_summary())
            assert "error" in res_unv
            assert "verify" in res_unv["error"].lower()

        # ------------------------------------------------------------------
        # 3b. Unexpected exception from verified_person_id -> FAILS CLOSED (C113)
        #     even on a task with NO spoofed gateway metadata (never falls back to /system/*).
        # ------------------------------------------------------------------
        clean_agent = _fake_agent(
            base_url=collector.base_url,
            named_agent_type="TeamArchitect",
            meta=None,
        )
        with (
            _bound_agent(clean_agent),
            patch.object(
                telemetry_tools,
                "verified_person_id",
                side_effect=RuntimeError("authority verification failed"),
            ),
        ):
            res_err = json.loads(await telemetry_tools.get_telemetry_summary())
            assert "error" in res_err
            assert "verify" in res_err["error"].lower()
            assert "counts" not in res_err

        # ------------------------------------------------------------------
        # 3b2. Ownerless non-system agent -> FAILS CLOSED (C121(4))
        #      Only genuine system-origin work reads /system/*.
        # ------------------------------------------------------------------
        with (
            _bound_agent(clean_agent),
            patch.object(telemetry_tools, "verified_person_id", return_value=None),
        ):
            res_ownerless = json.loads(await telemetry_tools.get_telemetry_summary())
            assert "error" in res_ownerless
            assert "verified person" in res_ownerless["error"].lower()
            assert "counts" not in res_ownerless

        # ------------------------------------------------------------------
        # 3c. Server-side max_spans cuts >512 KiB traces before HTTP serialization (C114, C116)
        #     and byte-cap errors on get_telemetry_trace name only max_spans.
        # ------------------------------------------------------------------
        big_trace = "55555555555555555555555555555555"
        async with aiohttp.ClientSession() as session:
            # Build 400 spans with realistic Strands-sized attributes (~1.6 KiB each -> >600 KiB raw).
            def _rich_span(idx: int) -> dict:
                sp = _span(
                    big_trace,
                    f"555500000000{idx:04x}",
                    "person",
                    "alice",
                    f"span-{idx}",
                )
                if idx > 0:
                    sp["parentSpanId"] = f"555500000000{idx - 1:04x}"
                sp["attributes"].extend(
                    [
                        {"key": "gen_ai.system", "value": {"stringValue": "anthropic"}},
                        {
                            "key": "gen_ai.request.model",
                            "value": {"stringValue": "claude-sonnet-4-20250514-" + ("x" * 120)},
                        },
                        {
                            "key": "gen_ai.operation.name",
                            "value": {"stringValue": "chat"},
                        },
                        {
                            "key": "gen_ai.tool.name",
                            "value": {"stringValue": "web_search_" + ("y" * 120)},
                        },
                        {
                            "key": "gen_ai.usage.input_tokens",
                            "value": {"intValue": str(1000 + idx)},
                        },
                        {
                            "key": "gen_ai.usage.output_tokens",
                            "value": {"intValue": str(250 + idx)},
                        },
                        {
                            "key": "ua.top_level_task_id",
                            "value": {"stringValue": "task_big_" + ("z" * 120)},
                        },
                        {
                            "key": "ua.task_id",
                            "value": {"stringValue": "subtask_big_" + ("w" * 120)},
                        },
                        {
                            "key": "ua.agent_id",
                            "value": {"stringValue": "worker_big_" + ("v" * 120)},
                        },
                    ]
                )
                return sp

            async with session.post(
                f"{collector.base_url}/v1/traces",
                headers=ingest_headers,
                json={
                    "resourceSpans": [
                        {
                            "resource": {
                                "attributes": [
                                    {"key": "service.name", "value": {"stringValue": "ua"}}
                                ]
                            },
                            "scopeSpans": [
                                {
                                    "scope": {"name": "ua.test"},
                                    "spans": [_rich_span(i) for i in range(400)],
                                }
                            ],
                        }
                    ]
                },
            ) as resp:
                assert resp.status == 200

            # Confirm the unbounded full trace exceeds 512 KiB on the wire.
            async with session.get(
                f"{collector.base_url}/api/agent/telemetry/person/traces/{big_trace}",
                headers={"Authorization": "Bearer acq-agent-tok"},
                params={"owner": "alice"},
            ) as full_resp:
                assert full_resp.status == 200
                full_raw = await full_resp.read()
                assert len(full_raw) > 512 * 1024

        with (
            _bound_agent(alice_agent),
            patch.object(telemetry_tools, "verified_person_id", return_value="alice"),
        ):
            trimmed = json.loads(
                await telemetry_tools.get_telemetry_trace(big_trace, max_spans=15)
            )
            assert "error" not in trimmed
            assert trimmed["span_count"] == 400
            assert trimmed["truncated"] is True
            assert trimmed["returned_span_count"] == 15
            assert len(trimmed["spans"]) == 15
            assert trimmed["spans"][0]["depth"] == 0
            assert trimmed["spans"][-1]["depth"] == 14

            with patch.object(telemetry_tools, "_MAX_TRACE_FETCH_BYTES", 512):
                capped = json.loads(
                    await telemetry_tools.get_telemetry_trace(big_trace, max_spans=15)
                )
                assert capped.get("truncated") is True
                assert "error" in capped
                assert "max_spans" in capped["error"]
                assert "tool_name" not in capped["error"]
                assert "since/until" not in capped["error"]

        # ------------------------------------------------------------------
        # 4. Credential isolation: missing ACTIVITY_COLLECTOR_AGENT_QUERY_TOKEN fails closed
        #    even when INGEST/ADMIN/USER tokens remain set in os.environ!
        # ------------------------------------------------------------------
        monkeypatch.delenv("ACTIVITY_COLLECTOR_AGENT_QUERY_TOKEN", raising=False)
        monkeypatch.delenv("ACTIVITY_COLLECTOR_AGENT_QUERY_TOKEN_FILE", raising=False)
        with (
            _bound_agent(alice_agent),
            patch.object(telemetry_tools, "verified_person_id", return_value="alice"),
        ):
            res_no_tok = json.loads(await telemetry_tools.get_telemetry_summary())
            assert "error" in res_no_tok
            assert "ACTIVITY_COLLECTOR_AGENT_QUERY_TOKEN" in res_no_tok["error"]
