// Settings -> Tasks coordination display (task_controls.js): §7.8 waiting for another request & live claims.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import vm from "node:vm";

import { byClass, fakeDocument } from "./fake_dom.mjs";

const TASK_CONTROLS_SOURCE = readFileSync(
  new URL("../assistant_gateway/onboarding_web/assets/task_controls.js", import.meta.url),
  "utf8",
);

function buildPanel(document) {
  const panel = document.createElement("section");
  const summary = document.createElement("p");
  summary.className = "tasks-summary";
  const status = document.createElement("p");
  status.className = "tasks-status";
  const confirmation = document.createElement("div");
  confirmation.className = "tasks-confirmation";
  const content = document.createElement("div");
  content.className = "tasks-content";
  const refresh = document.createElement("button");
  refresh.className = "tasks-refresh";
  const purge = document.createElement("button");
  purge.className = "tasks-purge";
  panel.append(summary, status, refresh, purge, confirmation, content);
  document.body.appendChild(panel);
  return { panel, content };
}

test("Settings -> Tasks renders waiting for another request (title + end time) and live claims (§7.8)", async () => {
  const document = fakeDocument();
  document.createDocumentFragment = () => {
    const frag = document.createElement("div");
    frag.isFragment = true;
    return frag;
  };
  const { panel, content } = buildPanel(document);

  const payload = {
    tasks: [
      {
        root_task_id: "root_wait_1",
        state: "waiting",
        problem_statement: "Update Q4 board slides",
        is_current: true,
        is_parallel: true,
        waiting_for: {
          type: "request",
          title: "Q4 Board Deck",
          root_task_id: "root_other_1",
          ends_by: "2026-12-07T19:45:00.000Z",
        },
        claims: [
          {
            claim_id: "clm_1",
            resources: ["file:team/q4.md"],
            reason: "Editing Q4 totals",
            ends_at: "2026-12-07T19:30:00.000Z",
            extensions_left: 2,
          },
          {
            claim_id: "clm_2",
            resources: ["record:schedule:s1"],
            reason: "Adjusting cadence",
            ends_at: "2026-12-07T19:35:00.000Z",
            extensions_left: 1,
          },
        ],
        claims_total: 3,
      },
    ],
    total: 1,
    queued_count: 0,
    current_count: 1,
    inventory_digest: "a".repeat(64),
  };

  const sandboxWindow = {
    document,
    fetch: async () => ({
      ok: true,
      text: async () => JSON.stringify(payload),
    }),
    setInterval: () => 1,
    clearInterval: () => {},
    UAActionFeedback: {
      begin: () => () => {},
      beginRefresh: () => () => {},
    },
    UAPagination: {
      create: () => document.createElement("nav"),
    },
  };
  const context = vm.createContext({
    window: sandboxWindow,
    document,
    Date,
    Set,
    Map,
    Array,
    Number,
    String,
    Boolean,
    JSON,
    Math,
    Error,
    encodeURIComponent,
  });
  vm.runInContext(TASK_CONTROLS_SOURCE, context);

  const controls = sandboxWindow.UATaskControls.create({
    panel,
    agentId: "agent_lead_1",
    view: "active",
    headers: () => ({}),
  });
  controls.activate("website:web-chat:s1");
  // Let the async fetch + render microtasks flush.
  await new Promise(resolve => setImmediate(resolve));
  await new Promise(resolve => setImmediate(resolve));

  const waitingNodes = byClass(content, "task-waiting-for");
  assert.equal(waitingNodes.length, 1);
  assert.match(waitingNodes[0].textContent, /Waiting for another request: Q4 Board Deck · ends /);

  const claimsHeading = byClass(content, "task-claims-heading");
  assert.equal(claimsHeading.length, 1);
  assert.equal(claimsHeading[0].textContent, "Live claims (3):");

  const claimItems = byClass(content, "task-claim-item");
  assert.equal(claimItems.length, 2);
  assert.match(claimItems[0].textContent, /file:team\/q4\.md · Editing Q4 totals · until /);
  assert.match(claimItems[1].textContent, /record:schedule:s1 · Adjusting cadence · until /);

  const moreNodes = byClass(content, "task-claims-more");
  assert.equal(moreNodes.length, 1);
  assert.equal(moreNodes[0].textContent, "+1 more claim(s)");
  controls.clear();
});

test("Settings -> Schedules renders Schedule kind defaults card for admins and hides it for non-admins (Phase S)", async () => {
  const { createRuntimeViews } = await import("../assistant_gateway/onboarding_web/assets/chat_runtime_views.mjs");
  const document = fakeDocument();
  document.createDocumentFragment = () => {
    const frag = document.createElement("div");
    frag.isFragment = true;
    return frag;
  };
  const objectivesContent = document.createElement("div");
  const objectivesStatus = document.createElement("p");
  const objectivesUpdatedAt = document.createElement("span");
  const objectivesRefresh = document.createElement("button");
  const posted = [];
  let responsePayload = {
    schedules: [],
    kind_defaults: [
      {
        schedule_kind: "news brief",
        target_agent_type: "ResearchWorker",
        set_by: "usr_admin",
        set_at_utc: "2026-12-07T19:00:00+00:00",
      },
    ],
    can_manage_kind_defaults: true,
    available_agent_types: ["AnalystWorker", "ResearchWorker", "TeamLead"],
  };
  const origDoc = globalThis.document;
  const origWin = globalThis.window;
  globalThis.document = document;
  globalThis.window = {
    UAActionFeedback: { beginRefresh: () => () => {} },
    confirm: () => true,
  };
  try {
    const sharedState = {
      authSessionActive: true,
      runtimeControlsView: "schedules",
      runtimeControlsSessionKey: "website:web-chat:s1",
      runtimeControlsRequest: null,
      objectivesRequestInFlight: false,
      objectivesSnapshotSignature: "",
      runtimeControlSnapshots: new Map(),
      objectivesContent,
      objectivesUpdatedAt,
      permissionCsrfToken: "csrf_1",
    };
    const views = createRuntimeViews({
      sharedState,
      runtime_viewsState: { objectivesStatus, objectivesRefresh },
      lifecycle: { listen: (target, event, handler) => target.addEventListener(event, handler) },
      requestClient: {
        fetch: async (url, init) => {
          if (init && init.method === "POST") {
            posted.push({ url, body: JSON.parse(init.body) });
            return {
              ok: true,
              text: async () => JSON.stringify({ success: true, message: "Saved", kind_defaults: [] }),
            };
          }
          return { ok: true, text: async () => JSON.stringify(responsePayload) };
        },
      },
      operations: {
        uiElement: (tag, className, text) => {
          const el = document.createElement(tag);
          el.className = className || "";
          if (text !== undefined) el.textContent = text;
          return el;
        },
        parseApiResponse: async response => JSON.parse(await response.text()),
        formatShortLocalTimestamp: iso => String(iso),
        ensureRuntimeControlsSession: async () => {},
        timestampElement: () => null,
      },
    });

    await views.loadObjectives();
    const cards = byClass(objectivesContent, "schedule-kind-defaults-card");
    assert.equal(cards.length, 1);
    const rows = byClass(objectivesContent, "schedule-kind-default-label");
    assert.equal(rows.length, 1);
    assert.match(rows[0].textContent, /news brief → ResearchWorker · set by usr_admin/);
    const selectInputs = byClass(objectivesContent, "schedule-kind-agent-type-input");
    assert.equal(selectInputs.length, 1);
    assert.equal(selectInputs[0].tagName, "SELECT");
    assert.deepEqual(
      selectInputs[0].children.map(option => option.value),
      ["", "AnalystWorker", "ResearchWorker", "TeamLead"]
    );

    // Non-admin payload hides the Schedule kind defaults card.
    responsePayload = { schedules: [], kind_defaults: [], can_manage_kind_defaults: false };
    sharedState.objectivesSnapshotSignature = "";
    await views.loadObjectives();
    assert.equal(byClass(objectivesContent, "schedule-kind-defaults-card").length, 0);
  } finally {
    globalThis.document = origDoc;
    globalThis.window = origWin;
  }
});
