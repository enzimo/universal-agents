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
