import test from "node:test";
import assert from "node:assert/strict";
import { renderHostJoinList } from "../assistant_gateway/onboarding_web/assets/host_joins.mjs";

function makeFakeDocument() {
  function makeNode(tag) {
    const listeners = {};
    const node = {
      tagName: tag.toUpperCase(),
      className: "",
      dataset: {},
      children: [],
      _text: "",
      type: "",
      get textContent() {
        if (this.children.length === 0) return this._text;
        return this._text + this.children.map((c) => c.textContent).join("");
      },
      set textContent(value) {
        this._text = String(value);
        this.children = [];
      },
      appendChild(child) {
        this.children.push(child);
        return child;
      },
      addEventListener(event, fn) {
        listeners[event] = fn;
      },
      click() {
        if (listeners.click) listeners.click();
      },
    };
    return node;
  }
  return { createElement: makeNode };
}

test("renderHostJoinList hides approve button and shows inactive notice by default while keeping deny", () => {
  const doc = makeFakeDocument();
  const container = doc.createElement("div");
  const decisions = [];

  renderHostJoinList(
    doc,
    container,
    [
      {
        join_id: "join_edge_1",
        runtime: "edge-laptop-1",
        state: "pending",
        review_code: "ABCD2345",
        application_key: { key_id: "edge-k1", public_key: "PUBKEY" },
        teams: ["team_alpha"],
        roles: ["worker_host"],
        connection_class: "intermittent",
        session_limit: 4,
        tools: ["fn:files"],
        recommendation: {
          suggested_decision: "narrow",
          recommended_by_runtime: "lead-host-1",
          summary: "<script>alert(1)</script> Approve for researcher work",
        },
      },
    ],
    {
      onDecide(joinId, decision) {
        decisions.push([joinId, decision]);
      },
    }
  );

  assert.equal(container.children.length, 1);
  const card = container.children[0];
  assert.equal(card.dataset.joinId, "join_edge_1");
  assert.match(card.textContent, /ABCD2345/);
  assert.match(card.textContent, /edge-k1/);
  assert.match(card.textContent, /<script>alert\(1\)<\/script>/);
  assert.match(card.textContent, /not yet active/i);

  const actions = card.children.find((c) => c.className === "host-join-actions");
  assert.ok(actions);
  assert.equal(actions.children.length, 1);
  assert.equal(actions.children[0].textContent, "Deny");
  actions.children[0].click();
  assert.deepEqual(decisions, [["join_edge_1", "deny"]]);
});

test("renderHostJoinList renders approve and deny buttons when remoteHostsActive is explicitly enabled", () => {
  const doc = makeFakeDocument();
  const container = doc.createElement("div");
  const decisions = [];

  renderHostJoinList(
    doc,
    container,
    [
      {
        join_id: "join_edge_2",
        runtime: "edge-laptop-2",
        state: "pending",
        review_code: "EFGH6789",
        application_key: { key_id: "edge-k2", public_key: "PUBKEY" },
        teams: ["team_alpha"],
        roles: ["worker_host"],
        connection_class: "intermittent",
        session_limit: 4,
        tools: ["fn:files"],
      },
    ],
    {
      remoteHostsActive: true,
      onDecide(joinId, decision) {
        decisions.push([joinId, decision]);
      },
    }
  );

  const card = container.children[0];
  const actions = card.children.find((c) => c.className === "host-join-actions");
  assert.ok(actions);
  assert.equal(actions.children.length, 2);
  actions.children[0].click();
  actions.children[1].click();
  assert.deepEqual(decisions, [
    ["join_edge_2", "approve"],
    ["join_edge_2", "deny"],
  ]);
});
