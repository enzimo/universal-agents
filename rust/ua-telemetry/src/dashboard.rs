//! Upgraded `/user` and `/admin` telemetry web dashboards (Phase 4 / CP9).
//!
//! Preserves every live activity panel (`Objectives`, `Team`, `Tasks In Progress`, `Workers`,
//! `Recent Activity` on `/user`; `Objectives`, `Recent Admin Activity`, `Agents`, `Tasks`,
//! `Health` on `/admin`) driven by SSE live updates, while adding bounded telemetry analytics
//! views (token usage & coverage, latency & failovers, correlated action explorer, diagnostic
//! observations & skill candidates, local OTLP trace waterfall, and admin scopes/doctor).
//!
//! Security & operability invariants:
//! - Every dynamic value is escaped with `escapeHtml`; interactive controls use `data-*` attributes
//!   and delegated event listeners (never inline JS string interpolation).
//! - Analytics fetches are coalesced with a 10-second cooldown on SSE refresh events so bursts of
//!   live activity never trigger repeated heavy analytics queries (C12).
//! - Zero currency/dollar pricing fields; raw token counts and explicit `observed`/`partial`/`missing`
//!   coverage only.
//! - Zero auth tokens embedded in HTML/JS; external trace URLs are restricted to `http:`/`https:`.

use crate::http::favicon_link_tag;

/// Dashboard audience mode rendered by `render_dashboard_html`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DashboardMode {
    User,
    Admin,
}

impl DashboardMode {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::User => "user",
            Self::Admin => "admin",
        }
    }

    pub const fn telemetry_prefix(self) -> &'static str {
        match self {
            Self::User => "/api/user/telemetry",
            Self::Admin => "/api/admin/telemetry",
        }
    }
}

/// Escape text safely for server-side HTML interpolation (such as `<title>` and `<h1>`).
pub fn escape_html_text(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for ch in input.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&#39;"),
            _ => out.push(ch),
        }
    }
    out
}

/// Render the upgraded `/user` or `/admin` telemetry web dashboard HTML document.
pub fn render_dashboard_html(
    title: &str,
    summary_endpoint: &str,
    stream_endpoint: &str,
    mode: DashboardMode,
    debug_preview_enabled: bool,
) -> String {
    let safe_title = escape_html_text(title);
    let favicon = favicon_link_tag();
    let mode_js = serde_json::to_string(mode.as_str()).unwrap_or_else(|_| "\"user\"".into());
    let summary_js = serde_json::to_string(summary_endpoint).unwrap_or_else(|_| "\"\"".into());
    let stream_js = serde_json::to_string(stream_endpoint).unwrap_or_else(|_| "\"\"".into());
    let telemetry_prefix_js =
        serde_json::to_string(mode.telemetry_prefix()).unwrap_or_else(|_| "\"\"".into());
    let admin_debug_opt_in = mode == DashboardMode::Admin && debug_preview_enabled;

    let subtitle = match mode {
        DashboardMode::User => {
            "Live team activity, token usage coverage, tool outcomes, and local trace waterfall."
        }
        DashboardMode::Admin => {
            "Live operator activity, raw token usage & coverage, correlated tool actions, observations, local traces, frozen scopes, and storage doctor."
        }
    };

    let admin_controls = if mode == DashboardMode::Admin {
        let debug_checkbox = if admin_debug_opt_in {
            r#"<label class="ctrl-check"><input type="checkbox" id="ctl-debug" /> Include 4 KB debug previews</label>"#
        } else {
            ""
        };
        format!(
            r#"
      <label class="ctrl-item">Saved scope
        <select id="ctl-scope"><option value="">Live window</option></select>
      </label>
      <button type="button" id="btn-freeze-scope" class="btn-secondary">Freeze scope</button>
      {debug_checkbox}
      <button type="button" id="btn-doctor" class="btn-secondary">Run doctor</button>"#
        )
    } else {
        String::new()
    };

    let admin_doctor_section = if mode == DashboardMode::Admin {
        r#"<section class="panel wide" id="panel-doctor" hidden>
      <div class="row"><h2>Storage Doctor</h2><button type="button" id="btn-doctor-close" class="btn-secondary">Hide</button></div>
      <div id="doctor-body" class="muted">Click "Run doctor" to check database health and retention status.</div>
    </section>"#
    } else {
        ""
    };

    let debug_param_js = if admin_debug_opt_in {
        r#"const dbgEl = document.getElementById("ctl-debug");
      if (dbgEl && dbgEl.checked) params.set("include_debug", "true");"#
    } else {
        ""
    };

    let active_scope_seq_js = if mode == DashboardMode::Admin {
        r#"function activeScopeThroughSequence() {
      const sel = document.getElementById("ctl-scope");
      if (!sel || !sel.value) return null;
      const seq = scopeWatermarks.get(sel.value);
      if (seq !== undefined) return seq;
      const opt = sel.selectedOptions && sel.selectedOptions[0];
      return opt && opt.dataset && opt.dataset.throughSequence ? opt.dataset.throughSequence : null;
    }"#
    } else {
        r#"function activeScopeThroughSequence() { return null; }"#
    };

    let admin_scope_param_js = if mode == DashboardMode::Admin {
        r#"const scopeEl = document.getElementById("ctl-scope");
      const scopeId = scopeEl ? scopeEl.value.trim() : "";"#
    } else {
        r#"const scopeId = "";"#
    };

    let change_listener_ids_js = if admin_debug_opt_in {
        r#"["ctl-window", "ctl-group-by", "ctl-status", "ctl-scope", "ctl-debug"]"#
    } else if mode == DashboardMode::Admin {
        r#"["ctl-window", "ctl-group-by", "ctl-status", "ctl-scope"]"#
    } else {
        r#"["ctl-window", "ctl-group-by", "ctl-status"]"#
    };

    let admin_script_block = if mode == DashboardMode::Admin {
        r#"
    async function loadAdminScopes() {
      const sel = document.getElementById("ctl-scope");
      if (!sel) return;
      const prev = sel.value;
      const resp = await fetch(apiUrl("/api/admin/telemetry/scopes"));
      if (!resp.ok) return;
      const data = await resp.json();
      const scopes = data.scopes || [];
      scopeWatermarks.clear();
      for (const s of scopes) {
        if (s.scope_id && s.through_sequence !== undefined && s.through_sequence !== null) {
          scopeWatermarks.set(String(s.scope_id), String(s.through_sequence));
        }
      }
      sel.innerHTML = `<option value="">Live window</option>` + scopes.map(s => `<option value="${escapeHtml(s.scope_id)}" data-through-sequence="${escapeHtml(s.through_sequence)}">${escapeHtml(s.name)} (seq <= ${escapeHtml(s.through_sequence)})</option>`).join("");
      sel.value = prev;
    }

    const freezeBtn = document.getElementById("btn-freeze-scope");
    if (freezeBtn) {
      freezeBtn.addEventListener("click", async () => {
        const name = `snapshot-${new Date().toISOString().slice(0, 19).replace(/[:T]/g, "-")}`;
        const resp = await fetch(apiUrl("/api/admin/telemetry/scopes"), {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ name }),
        });
        if (resp.ok) {
          const created = await resp.json();
          await loadAdminScopes();
          const sel = document.getElementById("ctl-scope");
          if (sel) sel.value = created.scope_id;
          await renderAnalytics();
        }
      });
    }
    const docBtn = document.getElementById("btn-doctor");
    const docPanel = document.getElementById("panel-doctor");
    const docClose = document.getElementById("btn-doctor-close");
    if (docClose && docPanel) docClose.addEventListener("click", () => { docPanel.hidden = true; });
    if (docBtn && docPanel) {
      docBtn.addEventListener("click", async () => {
        docPanel.hidden = false;
        document.getElementById("doctor-body").textContent = "Running doctor checks...";
        const resp = await fetch(apiUrl("/api/admin/telemetry/doctor"));
        if (!resp.ok) {
          document.getElementById("doctor-body").textContent = `Doctor check failed (HTTP ${resp.status}).`;
          return;
        }
        const doc = await resp.json();
        const c = doc.counts || {};
        document.getElementById("doctor-body").innerHTML = `
          <div class="row">${statusBadge(doc.ok ? "ok" : "failed")} <span class="muted">backend=${escapeHtml(doc.backend)}${c.estimated ? " (estimated counts)" : ""} • seq=${fmtNum(c.current_seq)}</span></div>
          <ul>${(doc.checks || []).map(ch => `<li>${statusBadge(ch.status)} <strong>${escapeHtml(ch.name)}</strong>: ${escapeHtml(ch.message)}</li>`).join("")}</ul>
        `;
      });
    }
    loadAdminScopes().then(() => renderAnalytics());"#
    } else {
        r#"
    renderAnalytics();"#
    };

    format!(
        r#"<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>{safe_title}</title>
  {favicon}
  <style>
    :root {{
      --bg: #f2f5f7;
      --fg: #17212b;
      --muted: #637083;
      --panel: rgba(255,255,255,.90);
      --line: #d8e0e7;
      --accent: #176b87;
      --good: #1f7a55;
      --warn: #a56012;
      --bad: #b42318;
    }}
    * {{ box-sizing: border-box; }}
    body {{ margin: 0; font-family: Inter, ui-sans-serif, system-ui, -apple-system, sans-serif; background: radial-gradient(circle at top left, #fff, var(--bg)); color: var(--fg); }}
    main {{ max-width: 1420px; margin: 0 auto; padding: 24px; }}
    h1, h2, h3 {{ margin: 0 0 10px; }}
    h2 {{ font-size: 18px; }}
    .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap: 16px; margin-bottom: 18px; }}
    .panel {{ background: var(--panel); backdrop-filter: blur(14px); border: 1px solid var(--line); border-radius: 14px; padding: 16px; box-shadow: 0 10px 30px rgba(18,37,54,.05); }}
    .wide {{ grid-column: 1 / -1; }}
    .objective-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(310px, 1fr)); gap: 12px; }}
    .objective {{ border: 1px solid var(--line); border-radius: 12px; padding: 14px; background: rgba(255,255,255,.72); }}
    .row {{ display: flex; gap: 8px; align-items: center; justify-content: space-between; flex-wrap: wrap; }}
    .controls {{ display: flex; gap: 12px; align-items: flex-end; flex-wrap: wrap; margin: 14px 0 18px; padding: 12px 16px; background: var(--panel); border: 1px solid var(--line); border-radius: 12px; }}
    .ctrl-item {{ display: flex; flex-direction: column; gap: 4px; font-size: 12px; color: var(--muted); }}
    .ctrl-check {{ display: flex; align-items: center; gap: 6px; font-size: 13px; color: var(--fg); padding-bottom: 6px; }}
    select, input[type="text"] {{ border: 1px solid var(--line); border-radius: 8px; padding: 6px 10px; font-size: 13px; background: #fff; color: var(--fg); }}
    button {{ border: 1px solid var(--accent); background: var(--accent); color: #fff; border-radius: 8px; padding: 7px 12px; font-size: 13px; cursor: pointer; }}
    button.btn-secondary {{ background: #fff; color: var(--fg); border-color: var(--line); }}
    button.btn-link {{ background: transparent; color: var(--accent); border: none; padding: 2px 4px; text-decoration: underline; }}
    .badge {{ display: inline-block; border: 1px solid var(--line); border-radius: 999px; padding: 2px 8px; font-size: 12px; color: var(--muted); }}
    .badge-ok {{ color: var(--good); border-color: #a6dfc5; background: #edf9f3; }}
    .badge-warn {{ color: var(--warn); border-color: #f0d0a0; background: #fef7eb; }}
    .badge-bad {{ color: var(--bad); border-color: #f5b5b0; background: #fef1f0; }}
    .kpi-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 10px; margin: 10px 0 14px; }}
    .kpi {{ background: #edf3f6; border-radius: 10px; padding: 10px 12px; }}
    .kpi-val {{ font-size: 20px; font-weight: 700; }}
    .kpi-lbl {{ font-size: 12px; color: var(--muted); }}
    .budget {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 6px; margin-top: 10px; }}
    .metric {{ background: #edf3f6; border-radius: 8px; padding: 7px; font-size: 12px; }}
    .subgoals {{ list-style: none; padding: 0; }}
    .subgoals li {{ border-left: 3px solid var(--line); padding-left: 9px; }}
    .subgoals li[data-status="completed"] {{ border-color: var(--good); }}
    .subgoals li[data-status="in_progress"] {{ border-color: var(--accent); }}
    .muted {{ color: var(--muted); }}
    .mono {{ font-family: 'SFMono-Regular', Consolas, monospace; font-size: 12px; }}
    table {{ width: 100%; border-collapse: collapse; font-size: 13px; margin-top: 8px; }}
    th, td {{ text-align: left; padding: 7px 8px; border-bottom: 1px solid var(--line); vertical-align: top; }}
    th {{ font-size: 12px; color: var(--muted); font-weight: 600; }}
    .bar-track {{ width: 90px; height: 8px; background: #e3eaef; border-radius: 999px; overflow: hidden; display: inline-block; vertical-align: middle; margin-right: 6px; }}
    .bar-fill {{ height: 100%; background: var(--accent); }}
    .wf-row {{ display: grid; grid-template-columns: 280px 1fr 78px; gap: 10px; align-items: center; padding: 4px 0; border-bottom: 1px solid #eef2f5; font-size: 12px; }}
    .wf-track {{ position: relative; height: 14px; background: #edf3f6; border-radius: 4px; overflow: hidden; }}
    .wf-bar {{ position: absolute; top: 1px; height: 12px; border-radius: 3px; background: var(--accent); min-width: 2px; }}
    .wf-bar-err {{ background: var(--bad); }}
    .detail-box {{ margin-top: 10px; padding: 10px 12px; border: 1px solid var(--line); border-radius: 10px; background: #f8fbfd; }}
    ul {{ padding-left: 18px; margin: 8px 0 0; }}
    li {{ margin: 6px 0; }}
    a {{ color: var(--accent); }}
    pre {{ white-space: pre-wrap; word-break: break-word; margin: 6px 0 0; font-size: 12px; }}
  </style>
</head>
<body>
  <main>
    <div class="row">
      <div>
        <h1>{safe_title}</h1>
        <p class="muted">{subtitle}</p>
      </div>
      <div id="live-status" class="badge">Connecting live stream...</div>
    </div>

    <div id="content" class="grid"></div>

    <div class="controls" id="telemetry-controls">
      <label class="ctrl-item">Time window
        <select id="ctl-window">
          <option value="1">Last 24 hours</option>
          <option value="7" selected>Last 7 days</option>
          <option value="30">Last 30 days</option>
        </select>
      </label>
      <label class="ctrl-item">Group token usage by
        <select id="ctl-group-by">
          <option value="model" selected>Model</option>
          <option value="provider">Provider</option>
          <option value="agent_type">Agent type</option>
          <option value="agent">Agent</option>
          <option value="task">Task</option>
          <option value="objective">Objective</option>
          <option value="schedule">Schedule</option>
          <option value="day">Day</option>
        </select>
      </label>
      <label class="ctrl-item">Filter tool
        <input type="text" id="ctl-tool" placeholder="e.g. web_search" />
      </label>
      <label class="ctrl-item">Action status
        <select id="ctl-status">
          <option value="">All statuses</option>
          <option value="completed">Completed</option>
          <option value="failed">Failed</option>
          <option value="denied">Denied</option>
          <option value="unresolved">Unresolved</option>
        </select>
      </label>
      {admin_controls}
      <button type="button" id="btn-refresh-analytics">Refresh analytics</button>
    </div>

    <div id="analytics-grid" class="grid">
      {admin_doctor_section}
      <section class="panel wide" id="panel-usage">
        <div class="row">
          <h2>Token Usage &amp; Latency</h2>
          <span id="scope-banner" class="badge">Default 7-day window</span>
        </div>
        <div id="usage-kpis" class="kpi-grid"></div>
        <div id="usage-table" class="muted">Loading token usage...</div>
      </section>

      <section class="panel wide" id="panel-actions">
        <div class="row">
          <h2>Tool Outcomes &amp; Correlated Actions</h2>
          <span class="muted">Latest attempt status, retries, and failures</span>
        </div>
        <div id="tools-summary" class="muted">Loading tool summary...</div>
        <div id="actions-table" class="muted">Loading correlated actions...</div>
        <div id="action-detail" class="detail-box" hidden></div>
      </section>

      <section class="panel" id="panel-observations">
        <div class="row">
          <h2>Observations &amp; Skill Candidates</h2>
          <span class="muted">Failures, denials, retries, failovers, and repeated patterns</span>
        </div>
        <div id="observations-body" class="muted">Loading observations...</div>
      </section>

      <section class="panel" id="panel-traces">
        <div class="row">
          <h2>Local Trace Waterfall</h2>
          <span class="muted">Metadata-only OTLP spans</span>
        </div>
        <div id="traces-list" class="muted">Loading traces...</div>
        <div id="trace-waterfall" class="detail-box" hidden></div>
      </section>
    </div>
  </main>
  <script>
    const mode = {mode_js};
    const summaryEndpoint = {summary_js};
    const streamEndpoint = {stream_js};
    const telemetryPrefix = {telemetry_prefix_js};
    const ANALYTICS_COOLDOWN_MS = 10000;

    let cachedActions = [];
    const scopeWatermarks = new Map();
    let lastAnalyticsFetchAt = 0;
    let analyticsTimer = null;
    let analyticsInFlight = false;
    let analyticsPending = false;

    function apiUrl(path) {{
      return new URL(path, window.location.origin).toString();
    }}

    function escapeHtml(value) {{
      return String(value ?? "")
        .replace(/&/g, "&amp;")
        .replace(/</g, "&lt;")
        .replace(/>/g, "&gt;")
        .replace(/"/g, "&quot;")
        .replace(/'/g, "&#39;");
    }}

    function safeTraceLink(value) {{
      if (!value) return "";
      try {{
        const url = new URL(String(value), window.location.origin);
        if (url.protocol !== "http:" && url.protocol !== "https:") return "";
        return `<div><a href="${{escapeHtml(url.toString())}}" target="_blank" rel="noreferrer">external trace</a></div>`;
      }} catch (_error) {{
        return "";
      }}
    }}

    function fmtNum(val) {{
      if (val === null || val === undefined) return "-";
      return Number(val).toLocaleString();
    }}

    function statusBadge(status) {{
      const s = String(status || "unknown");
      let cls = "badge";
      if (s === "completed" || s === "ok") cls += " badge-ok";
      else if (s === "failed" || s === "denied" || s === "high") cls += " badge-bad";
      else if (s === "unresolved" || s === "unresolved_at_freeze" || s === "medium" || s === "warn") cls += " badge-warn";
      return `<span class="${{cls}}">${{escapeHtml(s)}}</span>`;
    }}

    function renderObjectives(objectives) {{
      return `<section class="panel wide"><div class="row"><h2>Objectives</h2><span class="muted">goals, subgoals, evidence, and bounded runs</span></div>
        <div class="objective-grid">${{(objectives || []).map(item => {{
          const policy = item.work_policy || null;
          const sessions = item.work_sessions || [];
          const latest = sessions[0] || null;
          const budget = latest?.budget || policy?.budget || {{}};
          const checkpointToolReserve = Number(budget.checkpoint_reserve_tool_calls || 0);
          const materialToolAllowance = Math.max(0, Number(budget.tool_calls || 0) - checkpointToolReserve);
          const checkpoints = item.checkpoints || [];
          return `<article class="objective">
            <div class="row"><strong>${{escapeHtml(item.objective_title || item.objective_id)}}</strong><span class="badge">${{escapeHtml(item.status || "unknown")}}</span></div>
            <div class="muted mono">${{escapeHtml(item.objective_id)}}</div>
            <p>${{escapeHtml(item.desired_outcome || item.latest_summary || "No desired outcome snapshot yet.")}}</p>
            <div><strong>Progress</strong>: ${{escapeHtml(item.progress_summary || "No evidence delta recorded.")}}</div>
            <div class="muted">Focus: ${{escapeHtml(item.current_focus || "-")}}</div>
            <ul class="subgoals">${{(item.subgoals || []).map(step => `<li data-status="${{escapeHtml(step.status || "planned")}}"><strong>${{escapeHtml(step.title || step.description || "Subgoal")}}</strong><div class="muted">${{escapeHtml(step.status || "planned")}}${{step.result_summary ? " • " + escapeHtml(step.result_summary) : ""}}</div></li>`).join("") || "<li>No current subgoals.</li>"}}</ul>
            ${{policy ? `<div class="row"><span class="badge">time-boxed: ${{escapeHtml(policy.profile_name)}} (${{escapeHtml(policy.profile_source || "configured")}})</span><span class="muted">next: ${{escapeHtml(policy.next_run_at || "scheduler pending")}}</span></div>` : `<span class="badge">continuous execution</span>`}}
            ${{latest ? `<div class="budget"><div class="metric">${{escapeHtml(latest.status)}}<br><span class="muted">session</span></div><div class="metric">${{escapeHtml(latest.total_tokens_used)}} / ${{escapeHtml(budget.total_tokens)}}<br><span class="muted">session tokens</span></div><div class="metric">${{escapeHtml(latest.turns_used)}} / ${{escapeHtml(budget.turns)}}<br><span class="muted">session turns</span></div><div class="metric">${{escapeHtml(latest.tool_calls_used)}} / ${{escapeHtml(budget.tool_calls)}}<br><span class="muted">session tool calls</span><br><span class="muted">${{escapeHtml(materialToolAllowance)}} work + ${{escapeHtml(checkpointToolReserve)}} checkpoint-only</span></div></div>` : ""}}
            ${{checkpoints[0] ? `<p class="muted"><strong>Latest checkpoint:</strong> ${{escapeHtml(checkpoints[0].health)}} — ${{escapeHtml(checkpoints[0].next_subgoal || checkpoints[0].act)}}</p>` : ""}}
          </article>`;
        }}).join("") || "<p>No Objective snapshots have been published.</p>"}}</div></section>`;
    }}

    function renderUser(payload) {{
      const team = payload.team || {{}};
      return `
        ${{renderObjectives(payload.objectives)}}
        <section class="panel">
          <h2>Team</h2>
          <div class="muted">Team: <span class="mono">${{escapeHtml(team.team_id || "-")}}</span></div>
          <div>Manager: ${{escapeHtml(team.manager_name || "-")}}</div>
          <div class="muted mono">${{escapeHtml(team.manager_agent_id || "")}}</div>
          <ul>${{Object.entries(team.team_composition || {{}}).map(([name,count]) => `<li>${{escapeHtml(name)}}: ${{escapeHtml(count)}}</li>`).join("")}}</ul>
        </section>
        <section class="panel">
          <h2>Tasks In Progress</h2>
          <ul>${{(payload.tasks_in_progress || []).map(task => `<li><strong>${{escapeHtml(task.current_summary)}}</strong><div class="muted">${{escapeHtml(task.stage)}} • ${{escapeHtml(task.last_updated_at)}}</div><div>${{escapeHtml(task.current_detail || "")}}</div></li>`).join("") || "<li>No active tasks.</li>"}}</ul>
        </section>
        <section class="panel">
          <h2>Workers</h2>
          <ul>${{(team.active_workers || []).map(worker => `<li><strong>${{escapeHtml(worker.name || worker.agent_id)}}</strong> (${{escapeHtml(worker.named_agent_type || "unknown")}})<div class="muted">executing=${{escapeHtml(worker.is_executing)}} queue=${{escapeHtml(worker.top_level_queue_depth ?? "-")}} waiting=${{escapeHtml(worker.waiting_top_level_task_count ?? "-")}}</div></li>`).join("") || "<li>No live workers.</li>"}}</ul>
        </section>
        <section class="panel">
          <h2>Recent Activity</h2>
          <ul>${{(payload.recent_activity || []).map(item => `<li><strong>${{escapeHtml(item.summary)}}</strong><div class="muted">${{escapeHtml(item.created_at)}} • ${{escapeHtml(item.agent_name || "-")}}</div><div>${{escapeHtml(item.detail || "")}}</div></li>`).join("") || "<li>No recent activity.</li>"}}</ul>
        </section>
      `;
    }}

    function renderAdmin(payload) {{
      return `
        <div id="admin-objectives">${{renderObjectives(payload.objectives)}}</div>
        <section class="panel">
          <h2>Recent Admin Activity</h2>
          <ul>${{(payload.activity || []).map(item => `<li><strong>${{escapeHtml(item.summary)}}</strong><div class="muted">${{escapeHtml(item.created_at)}} • ${{escapeHtml(item.agent_name || "-")}} • ${{escapeHtml(item.stage)}}</div>${{safeTraceLink(item.trace_url)}}<div>${{escapeHtml(item.detail || "")}}</div></li>`).join("") || "<li>No activity.</li>"}}</ul>
        </section>
        <section class="panel">
          <h2>Agents</h2>
          <ul id="admin-agents"></ul>
        </section>
        <section class="panel">
          <h2>Tasks</h2>
          <ul id="admin-tasks"></ul>
        </section>
        <section class="panel">
          <h2>Health</h2>
          <pre id="admin-health"></pre>
        </section>
      `;
    }}

    async function renderLive() {{
      const content = document.getElementById("content");
      const response = await fetch(apiUrl(summaryEndpoint));
      if (!response.ok) return;
      const payload = await response.json();
      if (mode === "user") {{
        content.innerHTML = renderUser(payload);
        return;
      }}
      // C129(2): Draw the admin activity panel first, then fill secondary panels independently
      // via Promise.allSettled so one transient panel error never blanks out /admin.
      content.innerHTML = renderAdmin(payload);
      const fetchJson = (url) => fetch(apiUrl(url)).then(r => {{
        if (!r.ok) throw new Error(`HTTP ${{r.status}}`);
        return r.json();
      }});
      const [objRes, agentsRes, tasksRes, healthRes] = await Promise.allSettled([
        fetchJson("/api/admin/objectives"),
        fetchJson("/api/admin/agents"),
        fetchJson("/api/admin/tasks"),
        fetchJson("/api/admin/health"),
      ]);
      if (objRes.status === "fulfilled") {{
        const el = document.getElementById("admin-objectives");
        if (el) el.innerHTML = renderObjectives(objRes.value.objectives || []);
      }}
      if (agentsRes.status === "fulfilled") {{
        const el = document.getElementById("admin-agents");
        if (el) el.innerHTML = (agentsRes.value.agents || []).map(agent => `<li><strong>${{escapeHtml(agent.name || agent.agent_id)}}</strong> (${{escapeHtml(agent.named_agent_type || "unknown")}})<div class="muted">${{escapeHtml(agent.agent_id)}} • executing=${{escapeHtml(agent.is_executing)}} • paused=${{escapeHtml(agent.is_paused)}}</div></li>`).join("") || "<li>No agents.</li>";
      }}
      if (tasksRes.status === "fulfilled") {{
        const el = document.getElementById("admin-tasks");
        if (el) el.innerHTML = (tasksRes.value.tasks || []).map(task => `<li><strong>${{escapeHtml(task.current_summary)}}</strong><div class="muted">${{escapeHtml(task.top_level_task_id)}} • ${{escapeHtml(task.stage)}}</div></li>`).join("") || "<li>No tasks.</li>";
      }}
      if (healthRes.status === "fulfilled") {{
        const el = document.getElementById("admin-health");
        if (el) el.textContent = JSON.stringify(healthRes.value, null, 2);
      }}
    }}

    function buildQueryParams(extra) {{
      const params = new URLSearchParams();
      {admin_scope_param_js}
      if (scopeId) {{
        params.set("scope_id", scopeId);
      }} else {{
        const days = Number(document.getElementById("ctl-window").value || 7);
        const since = new Date(Date.now() - days * 86400 * 1000).toISOString();
        params.set("since", since);
      }}
      const toolVal = (document.getElementById("ctl-tool").value || "").trim();
      if (toolVal) params.set("tool_name", toolVal);
      {debug_param_js}
      if (extra) {{
        for (const [k, v] of Object.entries(extra)) {{
          if (v !== undefined && v !== null && String(v) !== "") params.set(k, String(v));
        }}
      }}
      return params.toString();
    }}

    function renderUsagePanel(summary, usage) {{
      const scope = summary.scope || {{}};
      const counts = summary.counts || {{}};
      const totals = usage.totals || {{}};
      const bannerParts = [];
      if (scope.scope_id) {{
        bannerParts.push(`Frozen scope: ${{scope.scope_name || scope.scope_id}} (seq <= ${{scope.through_sequence}})`);
      }} else {{
        bannerParts.push(`Window since ${{(scope.since || "").slice(0, 10) || "default"}}`);
      }}
      if (scope.retention_aged_out) bannerParts.push("Some older rows aged out by retention");
      if (scope.percentiles_sampled) bannerParts.push("Latency percentiles sampled");
      document.getElementById("scope-banner").textContent = bannerParts.join(" • ");

      const covText = `${{Number(totals.usage_coverage_pct || 0).toFixed(1)}}% (${{fmtNum(totals.observed_turns)}} obs / ${{fmtNum(totals.partial_turns)}} part / ${{fmtNum(totals.missing_turns)}} miss)`;
      const latText = `${{totals.latency_p50_ms ?? "-"}} / ${{totals.latency_p95_ms ?? "-"}} ms`;
      document.getElementById("usage-kpis").innerHTML = `
        <div class="kpi"><div class="kpi-val">${{fmtNum(counts.turns)}}</div><div class="kpi-lbl">Model turns</div></div>
        <div class="kpi"><div class="kpi-val">${{fmtNum(totals.total_tokens)}}</div><div class="kpi-lbl">Total tokens (in ${{fmtNum(totals.input_tokens)}} / out ${{fmtNum(totals.output_tokens)}})</div></div>
        <div class="kpi"><div class="kpi-val">${{fmtNum(totals.cache_read_tokens)}}</div><div class="kpi-lbl">Cache read tokens</div></div>
        <div class="kpi"><div class="kpi-val">${{escapeHtml(covText)}}</div><div class="kpi-lbl">Token usage coverage</div></div>
        <div class="kpi"><div class="kpi-val">${{fmtNum(totals.failover_count)}}</div><div class="kpi-lbl">Model failovers</div></div>
        <div class="kpi"><div class="kpi-val">${{escapeHtml(latText)}}</div><div class="kpi-lbl">Latency p50 / p95</div></div>
      `;

      const groups = usage.groups || [];
      if (!groups.length) {{
        document.getElementById("usage-table").innerHTML = `<p class="muted">No model turns recorded in this window.</p>`;
        return;
      }}
      document.getElementById("usage-table").innerHTML = `<table>
        <thead><tr><th>${{escapeHtml(usage.group_by || "model")}}</th><th>Turns</th><th>Total tokens</th><th>In / Out / Cache</th><th>Coverage</th><th>Failovers</th><th>p50 / p95 ms</th></tr></thead>
        <tbody>${{groups.map(g => {{
          const pct = Math.max(0, Math.min(100, Number(g.usage_coverage_pct || 0)));
          return `<tr>
            <td class="mono">${{escapeHtml(g.group_key)}}</td>
            <td>${{fmtNum(g.turn_count)}}</td>
            <td><strong>${{fmtNum(g.total_tokens)}}</strong></td>
            <td class="muted">${{fmtNum(g.input_tokens)}} / ${{fmtNum(g.output_tokens)}} / ${{fmtNum(g.cache_read_tokens)}}</td>
            <td><span class="bar-track"><span class="bar-fill" style="width:${{pct}}%"></span></span>${{pct.toFixed(1)}}%</td>
            <td>${{fmtNum(g.failover_count)}}</td>
            <td>${{g.latency_p50_ms ?? "-"}} / ${{g.latency_p95_ms ?? "-"}}</td>
          </tr>`;
        }}).join("")}}</tbody>
      </table>`;
    }}

    function renderActionsPanel(summary, actionsPayload) {{
      const topTools = summary.top_tools || [];
      if (topTools.length) {{
        document.getElementById("tools-summary").innerHTML = `<table>
          <thead><tr><th>Tool</th><th>Calls</th><th>Completed</th><th>Failed</th><th>Denied</th><th>Unresolved</th><th>Retries</th><th>p50 / p95 ms</th></tr></thead>
          <tbody>${{topTools.map(t => `<tr>
            <td class="mono">${{escapeHtml(t.tool_name)}}</td>
            <td>${{fmtNum(t.calls)}}</td>
            <td>${{fmtNum(t.completed)}}</td>
            <td>${{fmtNum(t.failed)}}</td>
            <td>${{fmtNum(t.denied)}}</td>
            <td>${{fmtNum(t.unresolved)}}</td>
            <td>${{fmtNum(t.retried)}}</td>
            <td>${{t.duration_p50_ms ?? "-"}} / ${{t.duration_p95_ms ?? "-"}}</td>
          </tr>`).join("")}}</tbody>
        </table>`;
      }} else {{
        document.getElementById("tools-summary").innerHTML = `<p class="muted">No tool calls recorded in this window.</p>`;
      }}

      const statusFilter = (document.getElementById("ctl-status").value || "").trim();
      const rawActions = actionsPayload.actions || [];
      cachedActions = statusFilter
        ? rawActions.filter(a => a.final_status === statusFilter || (statusFilter === "unresolved" && a.final_status === "unresolved_at_freeze"))
        : rawActions;

      if (!cachedActions.length) {{
        document.getElementById("actions-table").innerHTML = `<p class="muted">No correlated actions match the current filters.</p>`;
        document.getElementById("action-detail").hidden = true;
        return;
      }}
      document.getElementById("actions-table").innerHTML = `<table>
        <thead><tr><th>Action</th><th>Tool</th><th>Status</th><th>Attempts</th><th>Duration</th><th>Error</th><th>Started</th></tr></thead>
        <tbody>${{cachedActions.slice(0, 60).map((a, idx) => `<tr>
          <td><button type="button" class="btn-link mono" data-action-idx="${{idx}}">${{escapeHtml(a.action_id)}}</button>${{a.is_retry ? ' <span class="badge badge-warn">retry</span>' : ""}}</td>
          <td class="mono">${{escapeHtml(a.tool_name)}}${{a.operation_name ? "." + escapeHtml(a.operation_name) : ""}}</td>
          <td>${{statusBadge(a.final_status)}}</td>
          <td>${{fmtNum(a.attempt_count)}}</td>
          <td>${{a.duration_ms !== null && a.duration_ms !== undefined ? escapeHtml(a.duration_ms) + " ms" : "-"}}</td>
          <td class="mono">${{escapeHtml(a.error_kind || "-")}}</td>
          <td class="muted mono">${{escapeHtml(a.started_at)}}</td>
        </tr>`).join("")}}</tbody>
      </table>`;
    }}

    function showActionDetail(idx) {{
      const act = cachedActions[idx];
      const box = document.getElementById("action-detail");
      if (!act) {{ box.hidden = true; return; }}
      const previews = mode === "admin"
        ? `
          ${{act.denial_reason ? `<div><strong>Denial reason:</strong> ${{escapeHtml(act.denial_reason)}}</div>` : ""}}
          ${{act.redacted_input_preview ? `<div><strong>Redacted input preview:</strong><pre>${{escapeHtml(act.redacted_input_preview)}}</pre></div>` : ""}}
          ${{act.redacted_output_preview ? `<div><strong>Redacted output preview:</strong><pre>${{escapeHtml(act.redacted_output_preview)}}</pre></div>` : ""}}
          ${{act.debug_input_preview ? `<div><strong>Debug input preview (4 KB opt-in):</strong><pre>${{escapeHtml(act.debug_input_preview)}}</pre></div>` : ""}}
          ${{act.debug_output_preview ? `<div><strong>Debug output preview (4 KB opt-in):</strong><pre>${{escapeHtml(act.debug_output_preview)}}</pre></div>` : ""}}
        `
        : `<div class="muted">Input/output previews are hidden on the shared team view.</div>`;
      box.innerHTML = `
        <div class="row">
          <strong>Action <span class="mono">${{escapeHtml(act.action_id)}}</span></strong>
          ${{statusBadge(act.final_status)}}
        </div>
        <div class="muted">Tool: <span class="mono">${{escapeHtml(act.tool_name)}}</span> • Phases: <span class="mono">${{escapeHtml((act.phases || []).join(" -> "))}}</span> • Agent: ${{escapeHtml(act.agent_name || act.agent_id || "-")}}</div>
        ${{act.trace_id ? `<div>Trace: <button type="button" class="btn-link mono" data-trace-id="${{escapeHtml(act.trace_id)}}">${{escapeHtml(act.trace_id)}}</button></div>` : ""}}
        ${{previews}}
      `;
      box.hidden = false;
    }}

    function renderObservationsPanel(obsPayload) {{
      const items = obsPayload.observations || [];
      const skills = obsPayload.skill_candidates || [];
      const obsHtml = items.length
        ? `<ul>${{items.map(o => `<li>${{statusBadge(o.severity)}} <strong>${{escapeHtml(o.title)}}</strong><div class="muted">${{escapeHtml(o.summary)}}</div></li>`).join("")}}</ul>`
        : `<p class="muted">No anomalies detected in this window.</p>`;
      const skillsHtml = skills.length
        ? `<h3>Repeated tool patterns (skill candidates)</h3><ul>${{skills.map(c => `<li><span class="mono">${{escapeHtml((c.tool_sequence || []).join(" -> "))}}</span> <span class="muted">(${{fmtNum(c.occurrences)}} occurrences across ${{fmtNum(c.distinct_tasks)}} tasks)</span></li>`).join("")}}</ul>`
        : "";
      document.getElementById("observations-body").innerHTML = obsHtml + skillsHtml;
    }}

    function renderTracesPanel(tracesPayload) {{
      const traces = tracesPayload.traces || [];
      if (!traces.length) {{
        document.getElementById("traces-list").innerHTML = `<p class="muted">No local OTLP traces recorded in this window.</p>`;
        document.getElementById("trace-waterfall").hidden = true;
        return;
      }}
      document.getElementById("traces-list").innerHTML = `<table>
        <thead><tr><th>Trace</th><th>Root span</th><th>Spans</th><th>Duration</th><th>Errors</th></tr></thead>
        <tbody>${{traces.slice(0, 30).map(t => `<tr>
          <td><button type="button" class="btn-link mono" data-trace-id="${{escapeHtml(t.trace_id)}}">${{escapeHtml(t.trace_id.slice(0, 16))}}...</button></td>
          <td class="mono">${{escapeHtml(t.root_span_name)}}</td>
          <td>${{fmtNum(t.span_count)}}</td>
          <td>${{fmtNum(t.duration_ms)}} ms</td>
          <td>${{t.error_spans > 0 ? `<span class="badge badge-bad">${{fmtNum(t.error_spans)}}</span>` : "0"}}</td>
        </tr>`).join("")}}</tbody>
      </table>`;
    }}

    {active_scope_seq_js}

    async function loadTraceWaterfall(traceId) {{
      const box = document.getElementById("trace-waterfall");
      box.hidden = false;
      box.innerHTML = `<div class="muted">Loading trace <span class="mono">${{escapeHtml(traceId)}}</span>...</div>`;
      // C110: Honor the active frozen scope's through_sequence watermark when inspecting a trace.
      const seq = activeScopeThroughSequence();
      const qs = seq !== null && seq !== "" ? `?through_sequence=${{encodeURIComponent(seq)}}` : "";
      let resp;
      try {{
        resp = await fetch(apiUrl(`${{telemetryPrefix}}/traces/${{encodeURIComponent(traceId)}}${{qs}}`));
      }} catch (_err) {{
        box.innerHTML = `<div class="muted">Unable to load trace right now.</div>`;
        return;
      }}
      if (!resp.ok) {{
        box.innerHTML = `<div class="muted">Trace not available (HTTP ${{resp.status}}).</div>`;
        return;
      }}
      const detail = await resp.json();
      const spans = detail.spans || [];
      if (!spans.length) {{
        box.innerHTML = `<div class="muted">No spans found for this trace.</div>`;
        return;
      }}
      const minStart = Math.min(...spans.map(s => Number(s.start_time_unix_nano || 0)));
      const maxEnd = Math.max(...spans.map(s => Number(s.end_time_unix_nano || 0)));
      const totalSpanNs = Math.max(1, maxEnd - minStart);
      const rows = spans.map(s => {{
        const startPct = Math.max(0, Math.min(99, ((Number(s.start_time_unix_nano || 0) - minStart) / totalSpanNs) * 100));
        const durNs = Math.max(0, Number(s.end_time_unix_nano || 0) - Number(s.start_time_unix_nano || 0));
        const widthPct = Math.max(1, Math.min(100 - startPct, (durNs / totalSpanNs) * 100));
        const padPx = Math.min(12, Number(s.depth || 0)) * 14;
        const barCls = Number(s.status_code) === 2 ? "wf-bar wf-bar-err" : "wf-bar";
        return `<div class="wf-row">
          <div class="mono" style="padding-left:${{padPx}}px" title="${{escapeHtml(s.span_id)}}">${{escapeHtml(s.name)}}</div>
          <div class="wf-track"><div class="${{barCls}}" style="left:${{startPct.toFixed(2)}}%;width:${{widthPct.toFixed(2)}}%"></div></div>
          <div class="mono">${{fmtNum(s.duration_ms)}} ms</div>
        </div>`;
      }}).join("");
      box.innerHTML = `
        <div class="row">
          <strong>Trace <span class="mono">${{escapeHtml(detail.trace_id)}}</span></strong>
          <span class="muted">${{fmtNum(detail.span_count)}} spans • ${{fmtNum(detail.total_duration_ms)}} ms</span>
        </div>
        ${{rows}}
      `;
    }}

    function showPanelError(elementId, message) {{
      const el = document.getElementById(elementId);
      if (el) el.innerHTML = `<p class="muted">${{escapeHtml(message)}}</p>`;
    }}

    async function renderAnalytics() {{
      // C109: Queue a single follow-up refresh instead of dropping filter/scope changes made
      // while another analytics fetch is in flight.
      if (analyticsInFlight) {{
        analyticsPending = true;
        return;
      }}
      analyticsInFlight = true;
      lastAnalyticsFetchAt = Date.now();
      try {{
        const baseQs = buildQueryParams({{ limit: 100 }});
        const groupBy = document.getElementById("ctl-group-by").value || "model";
        const usageQs = buildQueryParams({{ group_by: groupBy }});
        const [sumRes, usageRes, actRes, obsRes, trRes] = await Promise.all([
          fetch(apiUrl(`${{telemetryPrefix}}/summary?${{baseQs}}`)),
          fetch(apiUrl(`${{telemetryPrefix}}/usage?${{usageQs}}`)),
          fetch(apiUrl(`${{telemetryPrefix}}/actions?${{baseQs}}`)),
          fetch(apiUrl(`${{telemetryPrefix}}/observations?${{baseQs}}`)),
          fetch(apiUrl(`${{telemetryPrefix}}/traces?${{baseQs}}`)),
        ]);
        // C111: Show concise plain-language error feedback instead of leaving panels stuck on "Loading...".
        let summaryData = null;
        if (sumRes.ok) {{
          summaryData = await sumRes.json();
        }}
        if (summaryData && usageRes.ok) {{
          renderUsagePanel(summaryData, await usageRes.json());
        }} else {{
          const badStatus = !sumRes.ok ? sumRes.status : usageRes.status;
          showPanelError("usage-table", `Unable to load token usage (HTTP ${{badStatus}}).`);
        }}
        if (summaryData && actRes.ok) {{
          renderActionsPanel(summaryData, await actRes.json());
        }} else {{
          const badStatus = !sumRes.ok ? sumRes.status : actRes.status;
          showPanelError("tools-summary", `Unable to load tool outcomes (HTTP ${{badStatus}}).`);
          showPanelError("actions-table", `Unable to load correlated actions (HTTP ${{badStatus}}).`);
        }}
        if (obsRes.ok) {{
          renderObservationsPanel(await obsRes.json());
        }} else {{
          showPanelError("observations-body", `Unable to load observations (HTTP ${{obsRes.status}}).`);
        }}
        if (trRes.ok) {{
          renderTracesPanel(await trRes.json());
        }} else {{
          showPanelError("traces-list", `Unable to load traces (HTTP ${{trRes.status}}).`);
        }}
      }} catch (_err) {{
        showPanelError("usage-table", "Unable to load token usage right now.");
        showPanelError("tools-summary", "Unable to load tool outcomes right now.");
        showPanelError("actions-table", "Unable to load correlated actions right now.");
        showPanelError("observations-body", "Unable to load observations right now.");
        showPanelError("traces-list", "Unable to load traces right now.");
      }} finally {{
        analyticsInFlight = false;
        if (analyticsPending) {{
          analyticsPending = false;
          renderAnalytics();
        }}
      }}
    }}

    function scheduleCoalescedAnalyticsRefresh() {{
      const elapsed = Date.now() - lastAnalyticsFetchAt;
      if (elapsed >= ANALYTICS_COOLDOWN_MS) {{
        renderAnalytics();
      }} else if (!analyticsTimer) {{
        analyticsTimer = setTimeout(() => {{
          analyticsTimer = null;
          renderAnalytics();
        }}, ANALYTICS_COOLDOWN_MS - elapsed);
      }}
    }}

    document.addEventListener("click", async (ev) => {{
      const actBtn = ev.target.closest("[data-action-idx]");
      if (actBtn) {{
        showActionDetail(Number(actBtn.dataset.actionIdx));
        return;
      }}
      const trBtn = ev.target.closest("[data-trace-id]");
      if (trBtn) {{
        await loadTraceWaterfall(trBtn.dataset.traceId);
        return;
      }}
    }});

    document.getElementById("btn-refresh-analytics").addEventListener("click", () => renderAnalytics());
    for (const id of {change_listener_ids_js}) {{
      const el = document.getElementById(id);
      if (el) el.addEventListener("change", () => renderAnalytics());
    }}
    document.getElementById("ctl-tool").addEventListener("keydown", (ev) => {{
      if (ev.key === "Enter") renderAnalytics();
    }});

    renderLive();
    {admin_script_block}

    const events = new EventSource(apiUrl(streamEndpoint));
    const statusEl = document.getElementById("live-status");
    events.onopen = () => {{
      statusEl.textContent = "Live SSE connected";
      statusEl.className = "badge badge-ok";
    }};
    events.onerror = () => {{
      statusEl.textContent = "Reconnecting live stream...";
      statusEl.className = "badge badge-warn";
    }};
    events.onmessage = (ev) => {{
      // C109: Ignore the initial `ready` handshake so page load does not duplicate fetches.
      try {{
        const msg = JSON.parse(ev.data);
        if (msg && msg.type === "ready") return;
      }} catch (_err) {{}}
      renderLive();
      scheduleCoalescedAnalyticsRefresh();
    }};
  </script>
</body>
</html>"#
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dashboard_html_escapes_title_preserves_live_panels_and_isolates_admin_controls() {
        let user_html = render_dashboard_html(
            "Team <script>alert(1)</script>",
            "/api/user/team-summary",
            "/api/stream/user",
            DashboardMode::User,
            true,
        );
        assert!(!user_html.contains("<script>alert(1)</script>"));
        assert!(user_html.contains("Team &lt;script&gt;alert(1)&lt;/script&gt;"));
        // Preserves every existing live panel
        for heading in [
            "Objectives",
            "Team",
            "Tasks In Progress",
            "Workers",
            "Recent Activity",
        ] {
            assert!(
                user_html.contains(heading),
                "user dashboard missing preserved panel {heading}"
            );
        }
        // New analytics panels present
        for section in [
            "Token Usage &amp; Latency",
            "Tool Outcomes &amp; Correlated Actions",
            "Observations &amp; Skill Candidates",
            "Local Trace Waterfall",
            "/api/user/telemetry",
            "/api/stream/user",
            "ANALYTICS_COOLDOWN_MS",
        ] {
            assert!(
                user_html.contains(section),
                "user dashboard missing section {section}"
            );
        }
        // Admin-only debug preview checkbox & doctor button NEVER rendered on /user!
        assert!(!user_html.contains("ctl-debug"));
        assert!(!user_html.contains("btn-doctor"));
        assert!(!user_html.contains("btn-freeze-scope"));

        let admin_html = render_dashboard_html(
            "Team Admin",
            "/api/admin/activity",
            "/api/stream/admin",
            DashboardMode::Admin,
            true,
        );
        assert!(admin_html.contains("ctl-debug"));
        assert!(admin_html.contains("btn-doctor"));
        assert!(admin_html.contains("btn-freeze-scope"));
        assert!(admin_html.contains("/api/admin/telemetry"));
        assert!(admin_html.contains("/api/admin/objectives"));
        assert!(admin_html.contains("Recent Admin Activity"));
    }
}
