// Settings -> Memories: who may hear a personal memory in a group chat (memory_controls.mjs).
import assert from "node:assert/strict";
import test from "node:test";

import { createMemoryControls, memoryMark } from "../assistant_gateway/onboarding_web/assets/memory_controls.mjs";
import { fakeDocument } from "./settings_fake_dom.mjs";

const settle = () => new Promise(resolve => setTimeout(resolve, 0));
const walk = node => [node, ...node.children.flatMap(walk)];

function memoryRow(extra = {}) {
  return { scope: "personal", memory_id: 4, fact_text: "Has diabetes", tags: [], updated_at_utc: "2027-01-01T00:00:00Z",
    record_digest: "a".repeat(64), available_actions: ["edit", "delete"], ...extra };
}

async function open(rows) {
  const document = fakeDocument();
  const sent = [];
  const make = tag => document.body.appendChild(document.createElement(tag));
  const client = {
    get: async () => ({ memories: rows, total: rows.length, has_more: false, can_create: true }),
    send: async (method, path, body) => {
      sent.push({ method, path, body });
      return { memory: memoryRow({ ...rows[0], ...body, marked_by: "person" }) };
    },
    beginAction: () => () => {}, beginRefresh: () => () => {}, paginate: () => document.createElement("nav"),
  };
  const content = make("div");
  const controls = createMemoryControls({
    content, status: make("p"), refreshButton: make("button"), newButton: make("button"), personalTab: make("button"),
    teamTab: make("button"), client, getSessionKey: () => "s1", isVisible: () => true,
    browser: { document, setTimeout, clearTimeout }, formatTime: value => value,
  });
  await controls.load();
  const button = label => walk(content).find(node => node.tagName === "BUTTON" && node.textContent === label);
  const chip = () => walk(content).find(node => node.classList.contains("memory-mark"));
  return { button, chip, content, sent };
}

test("the chip says in words what the mark means and who set it", () => {
  assert.equal(memoryMark({ sensitivity: "sensitive", marked_by: "person" }).label, "Sensitive");
  assert.equal(memoryMark({ sensitivity: "sensitive", marked_by: "agent" }).label, "Sensitive · suggested");
  assert.equal(memoryMark({ sensitivity: "ordinary" }).sensitive, false);
  assert.match(memoryMark({}).label, /Not reviewed/);
});

test("answering a suggestion sends only the mark, and the card then shows the person's choice", async () => {
  const page = await open([memoryRow({ sensitivity: "sensitive", marked_by: "agent" })]);
  assert.ok(page.button("Keep sensitive"));
  page.button("Fine to mention").dispatchEvent(new Event("click"));
  await settle();
  assert.deepEqual(page.sent, [{ method: "PATCH", path: "/api/web-chat/memories/personal/4",
    body: { session_key: "s1", record_digest: "a".repeat(64), sensitivity: "ordinary" } }]);
  assert.equal(page.chip().textContent, "Fine to mention in groups");
  assert.equal(page.button("Fine to mention"), undefined);
});

test("a memory the person marked asks nothing, and team memories have no mark", async () => {
  const own = await open([memoryRow({ sensitivity: "sensitive", marked_by: "person" })]);
  assert.equal(own.button("Keep sensitive"), undefined);
  const team = await open([memoryRow({ scope: "team" })]);
  assert.equal(team.chip(), undefined);
  assert.equal(team.button("Keep sensitive"), undefined);
});

test("saving new text does not turn an agent's suggestion into the person's choice", async () => {
  const page = await open([memoryRow({ sensitivity: "sensitive", marked_by: "agent" })]);
  page.button("Edit").dispatchEvent(new Event("click"));
  const form = walk(page.content).find(node => node.tagName === "FORM");
  form.dispatchEvent(new Event("submit", { cancelable: true }));
  await settle();
  assert.equal("sensitivity" in page.sent[0].body, false);
  assert.equal(page.sent[0].body.fact_text, "Has diabetes");
});
